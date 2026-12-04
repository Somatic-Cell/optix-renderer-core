#include <renderer/direct_lighting/render_session.hpp>

#include <renderer/gpu/render_session_resources.hpp>
#include <renderer/mesh_io/load_triangle_scene.hpp>
#include <renderer/optix_backend/triangle_shader_binding_table.hpp>
#include <renderer/optix_scene/triangle_scene.hpp>
#include <cuda_driver_wrapper/read_binary_file.hpp>

#include "launch_params.hpp"

#include <cstring>
#include <span>
#include <type_traits>

namespace renderer::direct_lighting
{
namespace cuda = cuda_driver_wrapper;
namespace math = cuda_render_math;
namespace
{
scene::TriangleMesh unit_rectangle()
{
    scene::TriangleMesh mesh;
    for (unsigned int i = 0; i < 4; ++i)
    {
        const auto p = emitter::unit_corner(i);
        mesh.positions.push_back({p.x, p.y, 0});
    }
    mesh.triangles = {{0, 1, 2}, {0, 2, 3}};
    return mesh;
}

// 単位正方形の 4 頂点を，光源の外周 4 頂点へ順番を保って写す．
scene::MeshInstance place_rectangle(std::uint32_t mesh_index, const emitter::Rectangle& light)
{
    return {mesh_index, {math::mat3f::from_columns(light.half_u, light.half_v, light.normal), light.center}};
}
} // namespace

struct RenderSession::Impl
{
    ImageExtent extent;
    gpu::RenderSessionResources resources;
    optix_backend::DeviceContext optix;
    optix_backend::TrianglePipeline pipeline;
    std::optional<optix_scene::TriangleScene> scene;
    optix_backend::TriangleShaderBindingTable sbt;
    cuda::DeviceBuffer lights;
    cuda::PinnedHostBuffer light_upload;
    LaunchParams params{};

    Impl(CUdevice device, const std::filesystem::path& module, const SessionOptions& options)
        : extent(options.extent), resources(device, extent, options.frame_slots, sizeof(LaunchParams), false),
          optix(resources.context(), options.optix_validation),
          pipeline(optix, cuda::read_binary_file(module),
              {.raygen = "__raygen__camera", .miss = "__miss__background", .closest_hit = "__closesthit__surface",
               .any_hit = "__anyhit__shadow", .payload_values = surface_payload_values})
    {
        static_assert(std::is_trivially_copyable_v<LaunchParams>);
        validate_sampling_and_material(options.lighting);
        params.width = extent.width;
        params.height = extent.height;
        params.camera = camera::prepare_camera(options.camera, extent);
        params.reflectance = options.lighting.reflectance;
        params.light_samples = options.lighting.light_samples;
        params.seed = options.lighting.seed;
        params.shadows = options.lighting.visibility;

        scene::TriangleScene source;
        if (options.model_path)
            source = mesh_io::load_triangle_scene(*options.model_path);
        // 床と全光源が 1 個の正方形メッシュを共有する．モデルのあるシーンには床を追加しない．
        const auto quad_index = static_cast<std::uint32_t>(source.meshes.size());
        if (!options.model_path || !options.lighting.lights.empty())
            source.meshes.push_back(unit_rectangle());
        if (!options.model_path)
            source.instances.push_back({quad_index, {math::mat3f::from_columns({4, 0, 0}, {0, 0, -4}, {0, 1, 0}), {}}});

        params.first_light_instance = static_cast<unsigned int>(source.instances.size());
        std::vector<emitter::Rectangle> prepared;
        prepared.reserve(options.lighting.lights.size());
        for (const auto& settings : options.lighting.lights)
        {
            const auto& light = prepared.emplace_back(emitter::prepare_rectangle(settings));
            source.instances.push_back(place_rectangle(quad_index, light));
        }
        resources.initialize([&] {
            scene.emplace(source, optix, resources.stream());
            params.traversable = scene->handle();
            const auto meshes = scene->meshes();
            sbt.upload(pipeline, resources.stream(), meshes.size(), [meshes](std::size_t i) {
                const auto& mesh = meshes[i];
                return MeshHitData{mesh.positions, mesh.vertex_indices, mesh.geometric_normals};
            });
            if (!prepared.empty())
            {
                static_assert(std::is_trivially_copyable_v<emitter::Rectangle>);
                const auto bytes = std::as_bytes(std::span(prepared));
                lights = cuda::DeviceBuffer(resources.context(), bytes.size());
                light_upload = cuda::PinnedHostBuffer(resources.context(), bytes.size());
                std::memcpy(light_upload.bytes().data(), bytes.data(), bytes.size());
                cuda::copy_host_to_device_async(lights.view(), light_upload.view(), resources.stream());
                params.lights = reinterpret_cast<const emitter::Rectangle*>(lights.device_ptr());
                params.light_count = static_cast<unsigned int>(prepared.size());
            }
        });
    }

    ~Impl() noexcept { resources.drain_noexcept(); }

    task_execution::MaintenanceStatus collect()
    {
        return resources.collect([this] {
            scene->release_build_inputs();
            sbt.release_upload();
            light_upload.close();
        });
    }

    bool try_advance()
    {
        static_cast<void>(collect());
        return resources.try_submit(
            [this](gpu::DeviceRGB32fImageView image, std::span<std::byte> storage) {
                auto frame = params;
                frame.pixels = reinterpret_cast<RGB32f*>(image.memory.data);
                std::memcpy(storage.data(), &frame, sizeof(frame));
            },
            [this](cuda::ConstDeviceMemoryView parameters) {
                optix_backend::check_optix(optixLaunch(pipeline.handle(), resources.stream().handle(),
                    parameters.data, parameters.size_bytes, &sbt.table(), extent.width, extent.height, 1),
                    "optixLaunch (direct lighting)");
            });
    }
};

std::filesystem::path module_path(const std::filesystem::path& module_directory)
{
    return module_directory / u8"" RENDERER_DIRECT_LIGHTING_MODULE_PATH;
}

RenderSession::RenderSession(CUdevice device, const std::filesystem::path& module, const SessionOptions& options)
    : impl_(std::make_unique<Impl>(device, module, options)) {}
RenderSession::~RenderSession() noexcept = default;

bool RenderSession::try_advance() { return impl_->try_advance(); }
void RenderSession::wait_for_frame_slot(std::stop_token stop) { impl_->resources.wait_for_frame_slot(stop); }
std::optional<gpu::SubmittedRGB32fImage> RenderSession::take_latest_image() { return impl_->resources.take_latest_image(); }
task_execution::MaintenanceStatus RenderSession::collect() { return impl_->collect(); }
void RenderSession::wait_idle() { impl_->resources.wait_idle(); }
CUcontext RenderSession::context() const noexcept { return impl_->resources.context(); }
ImageExtent RenderSession::extent() const noexcept { return impl_->extent; }
} // namespace renderer::direct_lighting
