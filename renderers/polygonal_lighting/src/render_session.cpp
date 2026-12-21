#include <renderer/polygonal_lighting/render_session.hpp>
#include <renderer/polygonal_lighting/prepare_lights.hpp>
#include <renderer/gpu/render_session_resources.hpp>
#include <renderer/optix_backend/device_context.hpp>
#include <renderer/optix_backend/error.hpp>
#include <renderer/optix_scene/surface_tables.hpp>
#include <renderer/optix_scene/mesh_light_tables.hpp>
#include <renderer/optix_scene/triangle_scene.hpp>
#include <renderer/optix_backend/triangle_shader_binding_table.hpp>
#include "launch_params.hpp"
#include "scene_preparation.hpp"

#include <cuda_driver_wrapper/read_binary_file.hpp>

#include <optix_stubs.h>

#include <cstddef>
#include <cstring>
#include <iterator>
#include <optional>
#include <span>
#include <type_traits>
#include <stdexcept>

namespace renderer::polygonal_lighting
{
namespace cuda = cuda_driver_wrapper;
namespace {

static_assert(std::is_trivially_copyable_v<LaunchParams>);
static_assert(std::is_standard_layout_v<LaunchParams>);

} // namespace

struct RenderSession::Impl
{
    SessionOptions options_;
    PolygonLights polygons_;
    gpu::RenderSessionResources resources_;
    camera::Camera camera_;
    optix_backend::DeviceContext optix_;
    std::optional<optix_backend::TrianglePipeline> pipeline_;
    std::optional<optix_scene::TriangleScene> scene_;
    optix_backend::TriangleShaderBindingTable sbt_;
    optix_scene::SurfaceTables surfaces_;
    optix_scene::MeshLightTables lights_;

    Impl(CUdevice device, const std::filesystem::path& module, const scene::Scene& source,
        std::span<const emitter::PreparedMeshLight> lights, const SessionOptions& options,
        const Report& report)
        : options_(options), polygons_(prepare_lights(options.lights)),
          resources_(device, options.extent, options.frame_slots, sizeof(LaunchParams), false),
          camera_(camera::prepare_camera(options.camera, options.extent)),
          optix_(resources_.context(), options.optix_validation)
    {
        resources_.initialize([&]
        {
            if (report) report("Creating the polygonal lighting pipeline...");
            // hit object から raygen で直接属性を読む．MASK だけが any-hit を必要とする．
            constexpr optix_backend::TriangleHitgroup hitgroups[] = {
                {}, {.any_hit = "__anyhit__mask"}
            };
            static_assert(std::size(hitgroups) == sbt::masked + 1);
            pipeline_.emplace(optix_, std::span<const char>(cuda::read_binary_file(module)),
                optix_backend::TrianglePipelinePrograms{
                    .raygen = "__raygen__reference", .miss = "__miss__background",
                    .hitgroups = hitgroups, .payload_values = 0});

            const auto& stream = resources_.stream();
            scene_.emplace(source.geometry, optix_, stream, [&](const scene::MeshInstance& instance)
            {
                const auto& material = source.materials[instance.material_index];
                return material.alpha_mode == scene::AlphaMode::mask ? sbt::masked : sbt::opaque;
            });
            sbt_.upload(*pipeline_, stream);
            surfaces_.upload(source, scene_->meshes(), stream);
            if (!lights.empty()) lights_.upload(lights, stream);
        });
    }

    ~Impl() noexcept { resources_.drain_noexcept(); }

    task_execution::MaintenanceStatus collect()
    {
        resources_.require_usable();
        return resources_.collect([&]
        {
            scene_->release_build_inputs();
            sbt_.release_upload();
            surfaces_.release_upload();
            if (!polygons_.count) lights_.release_upload();
        });
    }

    void set_camera(const camera::Settings& settings)
    {
        resources_.require_usable();
        const auto prepared = camera::prepare_camera(settings, options_.extent);
        options_.camera = settings;
        camera_ = prepared;
        resources_.invalidate_parameters();
    }

    bool try_advance()
    {
        static_cast<void>(collect());
        return resources_.try_submit(
            [this](gpu::DeviceRGB32fImageView image, std::span<std::byte> storage)
            {
                const LaunchParams parameters{reinterpret_cast<RGB32f*>(image.memory.data),
                    image.width, image.height, scene_->handle(), camera_,
                    surfaces_.view(), lights_.view(), options_.sampling, polygons_};
                std::memcpy(storage.data(), &parameters, sizeof(parameters));
            },
            [this](cuda::ConstDeviceMemoryView parameters)
            {
                optix_backend::check_optix(optixLaunch(
                    pipeline_->handle(), resources_.stream().handle(),
                    parameters.data, parameters.size_bytes, &sbt_.table(),
                    options_.extent.width, options_.extent.height, 1), "optixLaunch");
            });
    }
};

std::filesystem::path module_path(const std::filesystem::path& module_directory)
{
    return module_directory / u8"" RENDERER_POLYGONAL_LIGHTING_MODULE_PATH;
}

RenderSession::RenderSession(
    CUdevice device,
    const std::filesystem::path& module,
    scene::Scene source,
    const SessionOptions& options,
    Report report
)
{
    validate_sampling(options.sampling);
    const auto lights = detail::prepare_scene(source, !options.lights.empty());
    impl_ = std::make_unique<Impl>(device, module, source, lights, options, report);
}

RenderSession::~RenderSession() noexcept = default;

void RenderSession::set_lights(std::span<const LightSettings> lights)
{
    impl_->resources_.require_usable();
    if (impl_->polygons_.count == 0 || lights.empty())
        throw std::invalid_argument("set_lights requires an explicit, nonempty light list");
    impl_->polygons_ = prepare_lights(lights);
    impl_->resources_.invalidate_parameters();
}

void RenderSession::set_camera(const camera::Settings& settings)
{
    impl_->set_camera(settings);
}

bool RenderSession::try_advance()
{
    return impl_->try_advance();
}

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

} // namespace renderer::polygonal_lighting
