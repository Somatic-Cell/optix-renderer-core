#include <renderer/simple_raytracer/render_session.hpp>
#include <renderer/gpu/render_session_resources.hpp>
#include <renderer/optix_backend/device_context.hpp>
#include <renderer/optix_backend/error.hpp>
#include <renderer/mesh_io/load_triangle_scene.hpp>
#include <renderer/optix_scene/triangle_scene.hpp>
#include "pipeline.hpp"
#include "launch_params.hpp"

#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_memory.hpp>
#include <cuda_driver_wrapper/read_binary_file.hpp>

#include <optix_stubs.h>

#include <array>
#include <cstddef>
#include <cstring>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace renderer::simple_raytracer
{
namespace cuda = cuda_driver_wrapper;
namespace {

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord
{
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) HitRecord
{
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    MeshHitData data;
};

static_assert(offsetof(HitRecord, data) == OPTIX_SBT_RECORD_HEADER_SIZE);
static_assert(std::is_trivially_copyable_v<LaunchParams>);
static_assert(std::is_standard_layout_v<LaunchParams>);

scene::TriangleScene sample_scene()
{
    scene::TriangleMesh triangle{
        .positions = {{-0.75f, -0.65f, 0.0f}, {0.75f, -0.65f, 0.0f}, {0.0f, 0.75f, 0.0f}},
        .triangles = {{0, 1, 2}}
    };
    scene::TriangleScene scene;
    scene.meshes.push_back(std::move(triangle));
    scene.instances.push_back({.mesh_index = 0});
    return scene;
}

} // namespace

struct RenderSession::Impl
{
    SessionOptions                              options_;
    gpu::RenderSessionResources                 resources_;
    camera::Camera                              camera_;
    
    optix_backend::DeviceContext                optix_;
    std::unique_ptr<detail::Pipeline>           pipeline_;

    std::optional<optix_scene::TriangleScene>     scene_;
    cuda::DeviceBuffer                          sbt_buffer_;
    cuda::PinnedHostBuffer                      sbt_upload_;
    OptixShaderBindingTable                     sbt_{};
    SessionStatistics                           statistics_{};

    Impl(
        CUdevice device,
        const std::filesystem::path& module,
        SessionOptions options,
        const Report& report
    ) : options_(std::move(options)),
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

            if (report && options_.model_path)
                report("Loading triangle meshes...");
            scene_.emplace(options_.model_path ? mesh_io::load_triangle_scene(*options_.model_path) : sample_scene(),
                optix_, resources_.stream());
            ++statistics_.geometry_uploads;
            statistics_.gas_builds += scene_->meshes().size();
            ++statistics_.ias_builds;
            build_sbt(scene_->meshes());

            if (report)
            {
                report("Scene initialization submitted; renderer session is reusable.");
            }
        });
    } 

    ~Impl() noexcept { resources_.drain_noexcept(); }

    void build_sbt(std::span<const optix_scene::TriangleMeshView> meshes)
    {
        std::array<SbtRecord, 2> headers{};
        optix_backend::check_optix(optixSbtRecordPackHeader(pipeline_->raygen_program(), &headers[0]),
            "optixSbtRecordPackHeader (raygen)");
        optix_backend::check_optix(optixSbtRecordPackHeader(pipeline_->miss_program(), &headers[1]),
            "optixSbtRecordPackHeader (miss)");
        const auto total_bytes = sizeof(headers) + meshes.size() * sizeof(HitRecord);
        sbt_buffer_ = cuda::DeviceBuffer(resources_.context(), total_bytes);
        sbt_upload_ = cuda::PinnedHostBuffer(resources_.context(), total_bytes);
        auto* bytes = sbt_upload_.bytes().data();
        std::memcpy(bytes, headers.data(), sizeof(headers));
        HitRecord hit{};
        optix_backend::check_optix(optixSbtRecordPackHeader(pipeline_->hitgroup_program(), &hit),
            "optixSbtRecordPackHeader (hitgroup)");
        // 各配置の sbtOffset が，参照先メッシュのレコードを選ぶ．
        for (std::size_t i = 0; i < meshes.size(); ++i)
        {
            hit.data = {meshes[i].geometric_normals, static_cast<std::uint32_t>(i)};
            std::memcpy(bytes + sizeof(headers) + i * sizeof(HitRecord), &hit, sizeof(hit));
        }
        sbt_.raygenRecord = sbt_buffer_.device_ptr();
        sbt_.missRecordBase = sbt_buffer_.device_ptr() + sizeof(SbtRecord);
        sbt_.missRecordStrideInBytes = sizeof(SbtRecord);
        sbt_.missRecordCount = 1;
        sbt_.hitgroupRecordBase = sbt_buffer_.device_ptr() + sizeof(headers);
        sbt_.hitgroupRecordStrideInBytes = sizeof(HitRecord);
        sbt_.hitgroupRecordCount = static_cast<unsigned int>(meshes.size());
        cuda::copy_host_to_device_async(sbt_buffer_.view(), sbt_upload_.view(), resources_.stream());
        ++statistics_.sbt_uploads;
    }

    task_execution::MaintenanceStatus collect()
    {
        return resources_.collect([&]
        {
            scene_->release_build_inputs();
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
                    image.width, image.height, scene_->handle(), camera_, options_.visualization};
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

void RenderSession::set_visualization(Visualization mode)
{
    impl_->resources_.require_usable();
    if (impl_->options_.visualization == mode) return;
    impl_->options_.visualization = mode;
    impl_->resources_.invalidate_parameters();
}

Visualization RenderSession::visualization() const noexcept
{
    return impl_->options_.visualization;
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
