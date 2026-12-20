#include <renderer/simple_raytracer/render_session.hpp>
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
#include <cuda_driver_wrapper/context.hpp>

#include <optix_stubs.h>

#include <cstddef>
#include <cstring>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace renderer::simple_raytracer
{
namespace cuda = cuda_driver_wrapper;
namespace {

static_assert(std::is_trivially_copyable_v<LaunchParams>);
static_assert(std::is_standard_layout_v<LaunchParams>);

void validate_visualization(Visualization mode)
{
    switch (mode)
    {
    case Visualization::mesh_id:
    case Visualization::geometric_normal:
    case Visualization::instance_id:
    case Visualization::material_id:
    case Visualization::shading_normal:
    case Visualization::metallic_roughness:
    case Visualization::direct_lighting:
        return;
    }
    throw std::invalid_argument("Unknown visualization mode");
}

SessionOptions checked_options(SessionOptions options)
{
    validate_visualization(options.visualization);
    validate_direct_lighting(options.direct);
    return options;
}

} // namespace

struct RenderSession::Impl
{
    SessionOptions                              options_;
    detail::ScenePreparation                     preparation_;
    gpu::RenderSessionResources                 resources_;
    camera::Camera                              camera_;
    
    optix_backend::DeviceContext                optix_;
    std::unique_ptr<optix_backend::TrianglePipeline>           pipeline_;

    std::optional<optix_scene::TriangleScene>     scene_;
    optix_backend::TriangleShaderBindingTable      sbt_;
    optix_scene::SurfaceTables                    surfaces_;
    optix_scene::MeshLightTables                  lights_;
    bool                                        lights_ready_ = false;
    bool                                        light_setup_failed_ = false;
    SessionStatistics                           statistics_{};

    Impl(
        CUdevice device,
        const std::filesystem::path& module,
        scene::Scene source,
        SessionOptions options,
        const Report& report
    ) : options_(checked_options(std::move(options))),
        preparation_(detail::prepare_scene(source, options_.visualization)),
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
            
            // 不透明面のカメラレイには any-hit を登録しない．シャドウレイは両端の面を除外する．
            constexpr optix_backend::TriangleHitgroup hitgroups[] = {
                {.closest_hit = "__closesthit__triangle"},
                {.any_hit = "__anyhit__shadow"},
                {.closest_hit = "__closesthit__triangle", .any_hit = "__anyhit__masked_camera"},
                {.any_hit = "__anyhit__masked_shadow"}
            };
            static_assert(std::size(hitgroups) == sbt::masked + sbt::ray_count);
            pipeline_ = std::make_unique<optix_backend::TrianglePipeline>(
                optix_,
                std::span<const char>(cuda::read_binary_file(module)),
                optix_backend::TrianglePipelinePrograms{.raygen = "__raygen__camera", .miss = "__miss__background",
                    .hitgroups = hitgroups, .payload_values = 10}
            );

            ++statistics_.pipeline_builds;

            // 形状だけを転送する場合は any-hit から材質表を参照しない．
            const auto upload = preparation_.materials_available
                ? optix_scene::SurfaceUpload::with_materials : optix_scene::SurfaceUpload::geometry_only;
            scene_.emplace(source.geometry, optix_, resources_.stream(), [&](const scene::MeshInstance& instance)
            {
                if (upload == optix_scene::SurfaceUpload::geometry_only) return sbt::opaque;
                const auto& material = source.materials[instance.material_index];
                return material.alpha_mode == scene::AlphaMode::mask ? sbt::masked : sbt::opaque;
            });
            ++statistics_.geometry_uploads;
            statistics_.gas_builds += scene_->meshes().size();
            ++statistics_.ias_builds;
            sbt_.upload(*pipeline_, resources_.stream());
            ++statistics_.sbt_uploads;
            surfaces_.upload(source, scene_->meshes(), resources_.stream(), upload);
            if (options_.visualization == Visualization::direct_lighting)
                ensure_direct_lighting();

            if (report)
            {
                report("Scene initialization submitted; renderer session is reusable.");
            }
        });
    } 

    ~Impl() noexcept { resources_.drain_noexcept(); }

    void require_usable() const
    {
        resources_.require_usable();
        if (light_setup_failed_)
            throw std::logic_error("Light table upload failed; reconstruct the render session");
    }

    void ensure_direct_lighting()
    {
        if (lights_ready_) return;
        if (preparation_.direct_lighting_unavailable_reason)
            throw std::invalid_argument(*preparation_.direct_lighting_unavailable_reason);
        try
        {
            cuda::ScopedCurrentContext current(resources_.context());
            lights_.upload(preparation_.lights, resources_.stream());
            // 初めて使うときだけ転送を待つ．以降は同じ表を各フレームで参照する．
            cuda::synchronize_stream(resources_.stream());
            lights_.release_upload();
            current.restore();
        }
        catch (...)
        {
            light_setup_failed_ = true;
            // 転送途中の pinned メモリを，投入済み処理より先に破棄しない．
            try { cuda::synchronize_stream(resources_.stream()); } catch (...) {}
            throw;
        }
        lights_ready_ = true;
        ++statistics_.light_table_builds;
        statistics_.light_count = preparation_.lights.size();
        statistics_.light_table_bytes = lights_.size_bytes();
        // 転送完了後は，CPU の分布表も保持しない．
        std::vector<emitter::PreparedMeshLight>().swap(preparation_.lights);
    }

    void set_visualization(Visualization mode)
    {
        require_usable();
        validate_visualization(mode);
        if (mode == options_.visualization) return;
        if (mode == Visualization::metallic_roughness && !preparation_.materials_available)
            throw std::invalid_argument(*preparation_.direct_lighting_unavailable_reason);
        if (mode == Visualization::direct_lighting) ensure_direct_lighting();
        options_.visualization = mode;
        resources_.invalidate_parameters();
    }

    task_execution::MaintenanceStatus collect()
    {
        require_usable();
        return resources_.collect([&]
        {
            scene_->release_build_inputs();
            sbt_.release_upload();
            surfaces_.release_upload();
        });
    }

    void set_camera(const camera::Settings& settings)
    {
        require_usable();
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
                    image.width, image.height, scene_->handle(), camera_, options_.visualization,
                    surfaces_.view(), lights_.view(), options_.direct};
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
    CUdevice device,
    const std::filesystem::path& module,
    scene::Scene source,
    const SessionOptions& options,
    Report report
) : impl_(std::make_unique<Impl>(device, module, std::move(source), options, report))
{}

RenderSession::~RenderSession() noexcept = default;

void RenderSession::set_camera(const camera::Settings& settings)
{
    impl_->set_camera(settings);
}

void RenderSession::set_visualization(Visualization mode)
{
    impl_->set_visualization(mode);
}

Visualization RenderSession::visualization() const noexcept
{
    return impl_->options_.visualization;
}

bool RenderSession::materials_available() const noexcept
{
    return impl_->preparation_.materials_available;
}

const std::optional<std::string>& RenderSession::direct_lighting_unavailable_reason() const noexcept
{
    return impl_->preparation_.direct_lighting_unavailable_reason;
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