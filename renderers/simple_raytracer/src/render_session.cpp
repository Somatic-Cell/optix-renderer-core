#include <renderer/simple_raytracer/render_session.hpp>
#include <renderer/gpu/render_session_resources.hpp>
#include <renderer/optix_backend/device_context.hpp>
#include <renderer/optix_backend/error.hpp>
#include <renderer/image_types/image_layout.hpp>
#include "pipeline.hpp"
#include "launch_params.hpp"

#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_memory.hpp>
#include <cuda_driver_wrapper/read_binary_file.hpp>

#include <optix_stubs.h>
#include <vector_types.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <span>
#include <type_traits>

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

} // namespace

struct RenderSession::Impl
{
    SessionOptions                              options_;
    gpu::RenderSessionResources                 resources_;
    camera::Camera                              camera_;
    
    optix_backend::DeviceContext                optix_;
    std::unique_ptr<detail::Pipeline>           pipeline_;

    cuda::DeviceBuffer                          vertices_;
    cuda::DeviceBuffer                          sbt_buffer_;
    cuda::DeviceBuffer                          gas_;
    cuda::DeviceBuffer                          scratch_;

    cuda::PinnedHostBuffer                      vertex_upload_;
    cuda::PinnedHostBuffer                      sbt_upload_;

    OptixTraversableHandle                      traversable_ = 0;
    OptixShaderBindingTable                     sbt_{};
    SessionStatistics                           statistics_{};

    Impl(
        CUdevice device,
        const std::filesystem::path& module,
        SessionOptions options,
        const Report& report
    ) : options_(options),
        resources_(device, options_.extent, options_.frame_slots, sizeof(LaunchParams), options_.diagnose_unwritten_pixels),
        camera_(camera::prepare_camera(options_.camera, options_.extent)),
        optix_(resources_.context(), options_.optix_validation) 
    {
        resources_.initialize([&]
        {
            if(report)
            {
                report("Creating the persistent OptiX pipeline...");
            }
            
            pipeline_ = std::make_unique<detail::Pipeline>(
                optix_,
                std::span<const char>(cuda::read_binary_file(module))
            );

            ++statistics_.pipeline_builds;

            const auto context = resources_.context();
            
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

            if (report)
            {
                report("Uploading the scene and build its GAS once...");
            }


            cuda::copy_host_to_device_async(vertices_.view(), vertex_upload_.view(), resources_.stream());
            ++statistics_.geometry_uploads;

            cuda::copy_host_to_device_async(sbt_buffer_.view(), sbt_upload_.view(), resources_.stream());
            ++statistics_.sbt_uploads;

            optix_backend::check_optix(
                optixAccelBuild(
                    optix_.handle(),
                    resources_.stream().handle(),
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

            if (report)
            {
                report("Scene initialization submitted; renderer session is reusable.");
            }
        });
    } 

    ~Impl() noexcept { resources_.drain_noexcept(); }

    task_execution::MaintenanceStatus collect()
    {
        return resources_.collect([&]
        {
            scratch_.close();
            vertex_upload_.close();
            sbt_upload_.close();
        });
    }

    void set_camera(const camera::Settings& settings)
    {
        resources_.require_usable();
        const auto prepared_ = camera::prepare_camera(settings, options_.extent);
        options_.camera = settings;
        camera_ = prepared_;
        resources_.invalidate_parameters();
    }

    bool try_advance()
    {
        static_cast<void>(collect());
        return resources_.try_submit(
            [this](gpu::DeviceRGB32fImageView image, std::span<std::byte> storage)
            {
                const LaunchParams parameters{reinterpret_cast<RGB32f*>(image.memory.data),
                    image.width, image.height, traversable_, camera_};
                std::memcpy(storage.data(), &parameters, sizeof(parameters));
            },
            [this](cuda::ConstDeviceMemoryView parameters)
            {
                optix_backend::check_optix(optixLaunch(
                    pipeline_->handle(), resources_.stream().handle(),
                    parameters.data, parameters.size_bytes, &sbt_,
                    options_.extent.width, options_.extent.height, 1), "optixLaunch");
            });


    }

    SessionStatistics statistics() const noexcept
    {
        auto result = statistics_;
        const auto frames = resources_.statistics();
        result.parameter_uploads = frames.parameter_uploads;
        result.frame_allocations = frames.frame_allocations;
        result.render_launches = frames.frame_submissions;
        result.diagnostic_clears = frames.diagnostic_clears;
        return result;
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
{}

RenderSession::~RenderSession() noexcept = default;

void RenderSession::set_camera(const camera::Settings& settings)
{
    impl_->set_camera(settings);
}

bool RenderSession::try_advance() 
{
    return impl_->try_advance();
};

camera::Settings RenderSession::camera_settings() const 
{ 
    return impl_->options_.camera; 
}

void RenderSession::wait_for_frame_slot(std::stop_token stop)
{
    impl_->resources_.wait_for_frame_slot(stop);
}

std::optional<gpu::SubmittedRGB32fImage> RenderSession::take_latest_image()
{
    return impl_->resources_.take_latest_image();
}

task_execution::MaintenanceStatus RenderSession::collect()
{
    return impl_->collect();
}

void RenderSession::wait_idle()
{
    impl_->resources_.wait_idle();
}

CUcontext RenderSession::context() const noexcept
{
    return impl_->resources_.context();
}
std::shared_ptr<const void> RenderSession::context_lifetime() const
{
    return impl_->resources_.context_lifetime();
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
    return impl_->statistics();
}

} // namespace renderer::simple_raytracer