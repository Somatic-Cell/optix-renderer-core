#include <renderer/bsdf/eon.hpp>
#include <renderer/polygonal_lighting/render_session.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/event.hpp>

#include <cmath>
#include <iostream>
#include <span>
#include <stdexcept>

namespace
{
namespace pl = renderer::polygonal_lighting;
namespace cuda = cuda_driver_wrapper;
using namespace cuda_render_math;

constexpr renderer::bsdf::Eon eon{{0.4f, 0.4f, 0.4f}, 0.9f};

renderer::scene::Scene make_scene()
{
    renderer::scene::Scene scene;
    scene.materials.resize(3);
    scene.materials[0].reflectance = eon.reflectance;
    scene.materials[0].eon_roughness = eon.roughness;
    scene.materials[1].emission = {1, 0, 0};
    scene.materials[2].emission = {0, 0, 1};

    // 原点から見て手前の赤い正方形が奥の青い正方形をちょうど覆う．
    scene.geometry.meshes = {
        {.positions = {{-2, -2, 0}, {2, -2, 0}, {0, 2, 0}}, .triangles = {{0, 1, 2}}},
        {.positions = {{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}},
         .triangles = {{0, 2, 1}, {0, 3, 2}}}
    };
    scene.geometry.instances = {
        {.mesh_index = 0, .material_index = 0},
        {.mesh_index = 1, .material_index = 1},
        {.mesh_index = 1, .material_index = 2}
    };
    auto& scale = scene.geometry.instances[2].object_to_world.linear;
    scale(0, 0) = scale(1, 1) = scale(2, 2) = 2.0f;
    return scene;
}

// 高さ 1，半幅 1 の面を中点則で積分する．入射余弦と光源側の余弦はともに 1 / r．
double reference()
{
    constexpr int n = 128;
    constexpr float step = 2.0f / n;
    double sum = 0;
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x)
        {
            const vec3f delta{(x + 0.5f) * step - 1, (y + 0.5f) * step - 1, 1};
            const double r2 = dot(delta, delta);
            const auto f = eon.eval({0, 0, 1}, normalize(delta), renderer::bsdf::TransportMode::radiance);
            sum += f.x / (r2 * r2);
        }
    return sum * step * step;
}
} // namespace

int main()
try
{
    cuda::initialize_driver();
    pl::SessionOptions options;
    options.extent = {1, 1};
    options.camera.pose = {{0, 0, 0.25f}, {0, 0, 0}, {0, 1, 0}};
    options.camera.projection = renderer::camera::Orthographic{1};
    options.sampling = {.samples_per_light = 32768, .seed = 19};
    options.optix_validation = true;
    pl::RenderSession session(cuda::get_device(0), pl::module_path(u8"" RENDERER_MODULE_DIRECTORY),
        make_scene(), options);
    if (!session.try_advance()) throw std::runtime_error("描画を開始できません");
    const auto frame = session.take_latest_image();
    if (!frame) throw std::runtime_error("描画結果を取得できません");
    cuda::synchronize_event(frame->completion_event());
    renderer::RGB32f pixel{};
    cuda::copy_device_to_host(std::as_writable_bytes(std::span(&pixel, 1)), frame->image().memory);

    // 遮蔽を考慮しない場合，両光源は同じ立体角を占め，同じ輝度を与える．
    const double expected = reference();
    if (!(expected > 0 && std::abs(pixel.r - expected) < 0.02 * expected
            && pixel.g == 0 && std::abs(pixel.b - expected) < 0.02 * expected))
    {
        std::cerr << "Expected (" << expected << ", 0, " << expected << "), got ("
                  << pixel.r << ", " << pixel.g << ", " << pixel.b << ")\n";
        return 1;
    }
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}