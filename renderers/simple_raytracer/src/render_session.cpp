#include <renderer/simple_raytracer/render_session.hpp>
#include <renderer/gpu/output_frame_pool.hpp>
#include <renderer/optix_backend/device_context.hpp>
#include <renderer/optix_backend/error.hpp>
#include <renderer/image_types/image_layout.hpp>
#include "pipeline.hpp"
#include "launch_params.hpp"
#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/event.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_memory.hpp>
#include <cuda_driver_wrapper/read_binary_file.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <optix_stubs.h>
#include <vector_types.h>

#include <array>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <exception>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>


namespace renderer::simple_raytracer
{
namespace cuda = cuda_driver_wrapper;
namespace {

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord
{
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

static_assert(sizeof(SbtRecord) % OPTIX_SBT_RECORD_ALIGNMENT == 0);
static_assert(std::is_trivially_copyable_v<LaunchParams>);
static_assert(std::is_standard_layout_v<LaunchParams>);
static_assert(sizeof(float3) == 3 * sizeof(float));

SessionOptions checked_options(SessionOptions options)
{
    static_cast<void>(packed_image_bytes(
        options.extent.width, 
        options.extent.height,
        sizeof(RGB32f)
    ));

    if(options.frame_slots == 0)
    {
        throw std::invalid_argument("Frame slot count must be positive");
    }

    return options;
}

std::shared_ptr<cuda::RetainPrimaryContext> retain(CUdevice device)
{
    cuda::initialize_driver();
    return std::make_shared<cuda::RetainPrimaryContext>(device);
}

struct ParameterSlot
{
    cuda::DeviceBuffer parameters;
    cuda::PinnedHostBuffer upload;
    bool dirty = true;

    explicit ParameterSlot(CUcontext context)
    :   parameters(context, sizeof(LaunchParams)), 
        upload(context, sizeof(LaunchParams))
    {}
};

} // namespace

struct RenderSession::Impl
{
    SessionOptions                              options_;
    camera::Camera                              camera_;
    
    std::shared_ptr<cuda::RetainPrimaryContext> cuda_;
    optix_backend::DeviceContext                optix_;
    cuda::Stream                                stream_;
    std::unique_ptr<detail::Pipeline>           pipeline_;

    cuda::DeviceBuffer                          vertices_;
    cuda::DeviceBuffer                          sbt_buffer_;
    cuda::DeviceBuffer                          gas_;
    cuda::DeviceBuffer                          scratch_;

    cuda::PinnedHostBuffer                      vertex_upload_;
    cuda::PinnedHostBuffer                      sbt_upload_;

    cuda::Event                                 initialized_;
    gpu::OutputFramePool                        frames_;
    std::vector<ParameterSlot>                  parameters_;
    OptixTraversableHandle                      traversable_ = 0;
    OptixShaderBindingTable                     sbt_{};
    SessionStatistics                           statistics_{};

    bool pending_       = false;
    bool failed_        = false;
    bool setup_retired_ = false;

    Impl(
        CUdevice device,
        const std::filesystem::path& module,
        SessionOptions options,
        const Report& report
    ) : options_(checked_options(options)),
        camera_(camera::prepare_camera(options_.camera, options_.extent)),
        cuda_(retain(device)),
        optix_(cuda_->handle(), options_.optix_validation), 
        stream_(cuda_->handle()),
        initialized_(cuda_->handle(), static_cast<unsigned int>(CU_EVENT_DISABLE_TIMING) | static_cast<unsigned int>(CU_EVENT_BLOCKING_SYNC)),
        frames_(cuda_, stream_, options_.extent, options_.frame_slots)
    {
        try
        {
            // パイプラインの構築
            if(report)
            {
                report("Creating the persistent OptiX pipeline...");
            }
            
            pipeline_ = std::make_unique<detail::Pipeline>(
                optix_,
                std::span<const char>(cuda::read_binary_file(module))
            );

            ++statistics_.pipeline_builds;

            const auto context = cuda_->handle();
            
            // 頂点，SBT の作成とアップロード
            // 初期化
            // アップロード先
            vertices_ = cuda::DeviceBuffer(context, 3 * sizeof(float3));
            sbt_buffer_ = cuda::DeviceBuffer(context, 3 * sizeof(SbtRecord));
            // アップロード時に使う Pinned Buffer
            vertex_upload_ = cuda::PinnedHostBuffer(context, vertices_.size_bytes());
            sbt_upload_ = cuda::PinnedHostBuffer(context, sbt_buffer_.size_bytes());

            // メッシュの定義
            const std::array<float3, 3> vertices{
                {
                    {-0.75f, -0.65f, 0.0f}, 
                    {0.75f, -0.65f, 0.0f}, 
                    {0.0f, 0.75f, 0.0f}
                }
            };

            // Pinned memory にコピー
            std::memcpy(vertex_upload_.bytes().data(), vertices.data(), sizeof(vertices));

            CUdeviceptr vertex_address = vertices_.device_ptr();

            unsigned int flags = static_cast<unsigned int>(OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT);

            OptixBuildInput input{};
            input.type      = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
            input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
            input.triangleArray.vertexStrideInBytes = sizeof(float3);
            input.triangleArray.numVertices = 3;
            input.triangleArray.vertexBuffers = &vertex_address;
            input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_NONE;
            input.triangleArray.flags = &flags;
            input.triangleArray.numSbtRecords = 1;

            OptixAccelBuildOptions build{};
            build.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
            build.operation  = OPTIX_BUILD_OPERATION_BUILD;

            cuda::ScopedCurrentContext current(context);

            OptixAccelBufferSizes sizes{};

            // build の設定で input の gas を作ったときのメモリ使用量を計算
            optix_backend::check_optix(
                optixAccelComputeMemoryUsage(
                    optix_.handle(), &build, &input, 1, &sizes
                ),
                "optixAccelComputeMemoryUsage"
            );

            gas_ = cuda::DeviceBuffer(context, sizes.outputSizeInBytes);
            scratch_ = cuda::DeviceBuffer(context, sizes.tempSizeInBytes);

            std::array<SbtRecord, 3> records{};

            optix_backend::check_optix(
                optixSbtRecordPackHeader(pipeline_->raygen_program(), &records[0]),
                "optixSbtRecordPackHeader (raygen)"
            );
            optix_backend::check_optix(
                optixSbtRecordPackHeader(pipeline_->miss_program(), &records[1]),
                "optixSbtRecordPackHeader (miss)"
            );
            optix_backend::check_optix(
                optixSbtRecordPackHeader(pipeline_->hitgroup_program(), &records[2]),
                "optixSbtRecordPackHeader (hitgroup)"
            );

            std::memcpy(sbt_upload_.bytes().data(), records.data(), sizeof(records));

            sbt_.raygenRecord = sbt_buffer_.device_ptr();
            sbt_.missRecordBase = sbt_buffer_.device_ptr() + sizeof(SbtRecord);
            sbt_.missRecordStrideInBytes = sizeof(SbtRecord);
            sbt_.missRecordCount = 1;
            sbt_.hitgroupRecordBase = sbt_buffer_.device_ptr() + 2 * sizeof(SbtRecord);
            sbt_.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
            sbt_.hitgroupRecordCount = 1;

            statistics_.frame_allocations = options_.frame_slots;
            parameters_.reserve(options_.frame_slots);

            for(std::uint32_t i = 0; i < options_.frame_slots; ++i)
            {
                parameters_.emplace_back(context);
            }

            if (report)
            {
                report("Uploading the scene and build its GAS once...");
            }

            // 非同期処理の投入後に例外が出ても，終了処理でストリームを待つ
            pending_ = true;

            cuda::copy_host_to_device_async(vertices_.view(), vertex_upload_.view(), stream_);
            ++statistics_.geometry_uploads;

            cuda::copy_host_to_device_async(sbt_buffer_.view(), sbt_upload_.view(), stream_);
            ++statistics_.sbt_uploads;

            optix_backend::check_optix(
                optixAccelBuild(
                    optix_.handle(),
                    stream_.handle(),
                    &build,
                    &input,
                    1,
                    scratch_.device_ptr(),
                    scratch_.size_bytes(),
                    gas_.device_ptr(),
                    gas_.size_bytes(),
                    &traversable_,
                    nullptr,
                    0
                ),
                "optixAccelBuild"
            );
            ++statistics_.gas_builds;

            // for(std::size_t index = 0; index < parameters_.size(); ++index)
            // {
            //     auto& slot = parameters_[index];
            //     const LaunchParams params{
            //         reinterpret_cast<RGB32f*>(frames_.pixel_address(index)),
            //         options_.extent.width,
            //         options_.extent.height,
            //         traversable,
            //         camera_
            //     };

            //     std::memcpy(slot.upload.bytes().data(), &params, sizeof(params));

            //     cuda::copy_host_to_device_async(
            //         slot.parameters.view(),
            //         slot.upload.view(),
            //         stream_
            //     );

            //     ++statistics_.parameter_uploads;
            // }

            cuda::record_event(initialized_, stream_);
            current.restore();

            if (report)
            {
                report("Scene initialization submitted; renderer session is reusable.");
            }

        }
        catch(...)
        {
            failed_ = true;
            drain_noexcept();
            throw;
        }
    } 

    ~Impl() noexcept { drain_noexcept(); }

    void wait_idle()
    {
        if (!pending_) return;

        try
        {
            if (failed_)
            {
                // 投入中の失敗では，完了イベントが記録されていない可能性がある
                cuda::synchronize_stream(stream_);
            }
            else
            {
                if (statistics_.render_launches == 0)
                {
                    cuda::synchronize_event(initialized_);
                }
                frames_.wait_idle();
            }

            pending_ = false;
        }
        catch(...)
        {
            failed_ = true;
            throw;
        }

    }

    void drain_noexcept() noexcept{
        try
        {
            wait_idle();
        }
        catch(const std::exception& error)
        {
            std::fprintf(stderr, "[simple_raytracer session cleanup] %s\n", error.what());
        }
        catch(...)
        {
            std::fputs("[simple_raytracer session cleanup] unknown failure\n", stderr);
        }
    }

    task_execution::MaintenanceStatus collect()
    {
        try
        {
            frames_.check_error();
            if(setup_retired_)
            {
                return task_execution::MaintenanceStatus::idle;
            }

            if(!cuda::is_event_ready(initialized_))
            {
                return task_execution::MaintenanceStatus::pending;
            }

            // 初期化だけに使うバッファを解放する
            scratch_.close();
            vertex_upload_.close();
            sbt_upload_.close();
            for(auto& slot : parameters_)
            {
                slot.upload.close();
            }

            setup_retired_ = true;
            return task_execution::MaintenanceStatus::idle;
        }
        catch(...)
        {
            failed_ = true;
            throw;
        }
        
    }

    void require_usable() const
    {
        if (failed_)
        {
            throw std::logic_error("RenderSession failed; reconstruct it before use");
        }
    }

    void set_camera(const camera::Camera& camera)
    {
        require_usable();
        camera_ = camera;
        for (auto& slot : parameters_) slot.dirty = true;
    }

    bool try_advance()
    {
        require_usable();
        static_cast<void>(collect());

        const bool submitted = frames_.try_submit([this](std::size_t index, gpu::DeviceRGB32fImageView image)
        {
            pending_ = true;
            cuda::ScopedCurrentContext current(cuda_->handle());
            auto& slot = parameters_[index];
            if (slot.dirty)
            {
                // プールが前回の GPU 処理の完了と画像ハンドルの解放を確認してから呼ぶ．
                // 初回もここで転送し，同じ pinned バッファを転送中に書き換えない．
                const LaunchParams params{
                    reinterpret_cast<RGB32f*>(frames_.pixel_address(index)),
                    options_.extent.width, options_.extent.height, traversable_, camera_};
                std::memcpy(slot.upload.bytes().data(), &params, sizeof(params));
                cuda::copy_host_to_device_async(slot.parameters.view(), slot.upload.view(), stream_);
                slot.dirty = false;
                ++statistics_.parameter_uploads;
            }
            if (options_.diagnose_unwritten_pixels)
            {
                cuda::fill_device_bytes_async(image.memory, 0xff, stream_);
                ++statistics_.diagnostics_clears;
            }
            const auto& parameters = parameters_[index].parameters;
            optix_backend::check_optix(optixLaunch(
                pipeline_->handle(), 
                stream_.handle(),
                parameters.device_ptr(), 
                parameters.size_bytes(), 
                &sbt_,
                options_.extent.width, 
                options_.extent.height, 
                1), 
            "optixLaunch");
            current.restore();
        });
        if (submitted) ++statistics_.render_launches;
        return submitted;

    }

    void wait_for_frame_slot(std::stop_token stop)
    {
        require_usable();
        try 
        { 
            frames_.wait_for_slot(stop); 
        }
        catch (...) 
        { 
            failed_ = true; throw; 
        }
    }

    std::optional<gpu::SubmittedRGB32fImage> take_latest_image()
    {
        require_usable();
        return frames_.take_latest_image();
    }
};

std::filesystem::path module_path(const std::filesystem::path& module_directory)
{
    return module_directory / u8"" RENDERER_SIMPLE_RAYTRACER_MODULE_PATH;
}

RenderSession::RenderSession(
        CUdevice                        device, 
        const std::filesystem::path&    module,
        const SessionOptions&           options,
        Report                          report
) : impl_(std::make_unique<Impl>(device, module, options, report))
{
}

RenderSession::~RenderSession() noexcept = default;

void RenderSession::set_camera(const camera::Camera& camera)
{
    impl_->set_camera(camera);
}

bool RenderSession::try_advance() 
{
    return impl_->try_advance();
};

void RenderSession::wait_for_frame_slot(std::stop_token stop)
{
    impl_->wait_for_frame_slot(stop);
}

std::optional<gpu::SubmittedRGB32fImage> RenderSession::take_latest_image()
{
    return impl_->take_latest_image();
}

task_execution::MaintenanceStatus RenderSession::collect()
{
    return impl_->collect();
}

CUcontext RenderSession::context() const noexcept
{
    return impl_->cuda_->handle();
}
std::shared_ptr<const void> RenderSession::context_lifetime() const
{
    return impl_->cuda_;
}

ImageExtent RenderSession::extent() const noexcept
{
    return impl_->options_.extent;
}

std::uint32_t RenderSession::frame_slot_count() const noexcept
{
    return impl_->options_.frame_slots;
}

SessionStatistics RenderSession::statistics() const noexcept
{
    return impl_->statistics_;
}

} // namespace renderer::simple_raytracer