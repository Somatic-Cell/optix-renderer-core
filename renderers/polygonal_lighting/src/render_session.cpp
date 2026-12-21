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
#include "launch_timer.hpp"
#include "ltc_tables.hpp"
#include <cuda_driver_wrapper/device_buffer.hpp>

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

// 先頭パスは従来の seed のまま．2 パス目以降は SplitMix64 で PCG32 の初期状態を分ける．
std::uint64_t pass_seed(std::uint64_t seed, std::uint64_t pass) noexcept
{
    if (!pass) return seed;
    auto z = 0x9e3779b97f4a7c15ULL * pass;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return seed ^ (z ^ (z >> 31));
}

bool same_camera(const camera::Camera& a, const camera::Camera& b)
{
    const auto equal = [](auto u, auto v) { return u.x == v.x && u.y == v.y && u.z == v.z; };
    return a.projection == b.projection && a.half_width == b.half_width && a.half_height == b.half_height
        && equal(a.position, b.position) && equal(a.forward, b.forward)
        && equal(a.up, b.up) && equal(a.right, b.right);
}

// 対応外の面だけ MC で代用すると，LTC の計測に標本化が混入する．
std::optional<std::string> unsupported_ltc(const scene::Scene& source, const SessionOptions& options)
{
    if (options.lights.empty()) return "requires explicit polygon lights";
    for (const auto& instance : source.geometry.instances)
    {
        const auto& m = source.materials[instance.material_index];
        if (m.eon_roughness && *m.eon_roughness > 0.0f) return "no EON fit for '" + m.name + "'";
        if (!m.metallic_roughness) continue;
        if (m.metallic_roughness->anisotropic()) return "anisotropic GGX in '" + m.name + "'";
        if (options.ggx_diffuse != GgxDiffuse::lambert)
            return "set renderer.ggx_diffuse to 'lambert' for a matched GGX comparison";
    }
    return {};
}

struct LightingPipeline
{
    std::optional<optix_backend::TrianglePipeline> pipeline;
    optix_backend::TriangleShaderBindingTable sbt;

    void create(const optix_backend::DeviceContext& optix, std::span<const char> code,
        const char* raygen, const cuda::Stream& stream)
    {
        constexpr optix_backend::TriangleHitgroup hitgroups[] = {
            {}, {.any_hit = "__anyhit__mask"}
        };
        static_assert(std::size(hitgroups) == renderer::polygonal_lighting::sbt::masked + 1);
        pipeline.emplace(optix, code, optix_backend::TrianglePipelinePrograms{
            .raygen = raygen, .miss = "__miss__background", .hitgroups = hitgroups, .payload_values = 0});
        sbt.upload(*pipeline, stream);
    }
};
} // namespace

struct RenderSession::Impl
{
    SessionOptions options_;
    PolygonLights polygons_;
    gpu::RenderSessionResources resources_;
    camera::Camera camera_;
    optix_backend::DeviceContext optix_;
    std::optional<std::string> ltc_error_;
    LightingPipeline reference_, ltc_;
    std::optional<detail::LtcTables> tables_;
    detail::LaunchTimer timer_;
    cuda::DeviceBuffer history_;
    std::uint64_t passes_{};
    std::optional<optix_scene::TriangleScene> scene_;
    optix_scene::SurfaceTables surfaces_;
    optix_scene::MeshLightTables lights_;

    Impl(CUdevice device, const std::filesystem::path& module, const scene::Scene& source,
        std::span<const emitter::PreparedMeshLight> lights, const SessionOptions& options,
        const Report& report)
        : options_(options), polygons_(prepare_lights(options.lights)),
          resources_(device, options.extent, options.frame_slots, sizeof(LaunchParams), false),
          camera_(camera::prepare_camera(options.camera, options.extent)),
          optix_(resources_.context(), options.optix_validation),
          ltc_error_(unsupported_ltc(source, options)),
          timer_(resources_.context(), options.timing ? options.frame_slots : 0)
    {
        if (options.method == Method::ltc && ltc_error_)
            throw std::invalid_argument("LTC unavailable: " + *ltc_error_);
        resources_.initialize([&]
        {
            if (report) report("Creating the polygonal lighting pipeline...");
            const auto& stream = resources_.stream();
            const auto code = cuda::read_binary_file(module);
            reference_.create(optix_, code, "__raygen__reference", stream);
            if (!ltc_error_)
            {
                tables_.emplace(resources_.context());
                ltc_.create(optix_, code, "__raygen__ltc", stream);
            }
            // フレームプールと同じ寸法．出力は表示・保存中にも保持されるので履歴を兼用しない．
            if (options.progressive)
                history_ = cuda::DeviceBuffer(resources_.context(),
                    sizeof(RGB32f) * options.extent.width * options.extent.height);
            scene_.emplace(source.geometry, optix_, stream, [&](const scene::MeshInstance& instance)
            {
                const auto& material = source.materials[instance.material_index];
                return material.alpha_mode == scene::AlphaMode::mask ? sbt::masked : sbt::opaque;
            });
            surfaces_.upload(source, scene_->meshes(), stream);
            if (!lights.empty()) lights_.upload(lights, stream);
        });
    }

    ~Impl() noexcept { resources_.drain_noexcept(); }

    task_execution::MaintenanceStatus collect()
    {
        resources_.require_usable();
        const auto setup = resources_.collect([&]
        {
            scene_->release_build_inputs();
            reference_.sbt.release_upload();
            if (ltc_.pipeline) ltc_.sbt.release_upload();
            surfaces_.release_upload();
            if (!polygons_.count) lights_.release_upload();
        });
        return timer_.collect() ? setup : task_execution::MaintenanceStatus::pending;
    }

    void reset()
    {
        passes_ = 0;
        timer_.reset();
        resources_.invalidate_parameters();
    }

    void set_camera(const camera::Settings& settings)
    {
        resources_.require_usable();
        const auto prepared = camera::prepare_camera(settings, options_.extent);
        options_.camera = settings;
        if (same_camera(camera_, prepared)) return;
        camera_ = prepared;
        reset();
    }

    bool try_advance()
    {
        static_cast<void>(collect());
        const bool analytic = options_.method == Method::ltc;
        const bool accumulate = !analytic && options_.progressive;
        if (accumulate) resources_.invalidate_parameters();
        const auto& target = analytic ? ltc_ : reference_;
        const bool submitted = resources_.try_submit(
            [&](gpu::DeviceRGB32fImageView image, std::span<std::byte> storage)
            {
                auto sampling = options_.sampling;
                if (accumulate) sampling.seed = pass_seed(sampling.seed, passes_);
                const LaunchParams parameters{reinterpret_cast<RGB32f*>(image.memory.data),
                    image.width, image.height, scene_->handle(), camera_,
                    surfaces_.view(), lights_.view(), sampling, polygons_, options_.ggx_diffuse,
                    analytic ? tables_->matrix() : 0, analytic ? tables_->amplitude() : 0,
                    accumulate ? reinterpret_cast<RGB32f*>(history_.device_ptr()) : nullptr,
                    accumulate ? 1.0f / static_cast<float>(passes_ + 1) : 1.0f};
                std::memcpy(storage.data(), &parameters, sizeof(parameters));
            },
            [&](cuda::ConstDeviceMemoryView parameters)
            {
                const auto& stream = resources_.stream();
                timer_.submit(stream, [&]
                {
                    optix_backend::check_optix(optixLaunch(
                        target.pipeline->handle(), stream.handle(),
                        parameters.data, parameters.size_bytes, &target.sbt.table(),
                        options_.extent.width, options_.extent.height, 1), "optixLaunch");
                });
            });
        if (submitted && !analytic) passes_ = accumulate ? passes_ + 1 : 1;
        return submitted;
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
    impl_->reset();
}

void RenderSession::set_camera(const camera::Settings& settings)
{
    impl_->set_camera(settings);
}

void RenderSession::set_method(Method method)
{
    impl_->resources_.require_usable();
    if (method == impl_->options_.method) return;
    if (method == Method::ltc && impl_->ltc_error_)
        throw std::invalid_argument("LTC unavailable: " + *impl_->ltc_error_);
    impl_->options_.method = method;
    impl_->reset();
}

Method RenderSession::method() const noexcept { return impl_->options_.method; }
std::optional<std::string> RenderSession::ltc_unavailable_reason() const { return impl_->ltc_error_; }
std::uint64_t RenderSession::accumulated_samples_per_light() const noexcept
{
    return impl_->passes_ * impl_->options_.sampling.samples_per_light;
}
std::optional<float> RenderSession::last_gpu_ms() const noexcept { return impl_->timer_.last(); }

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
    impl_->timer_.collect();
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