#include <renderer/bsdf/eon.hpp>
#include <renderer/polygonal_lighting/render_session.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/event.hpp>

#include <cmath>
#include <iostream>
#include <span>
#include <stdexcept>
#include <utility>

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

renderer::RGB32f render(pl::RenderSession& session)
{
    if (!session.try_advance()) throw std::runtime_error("描画を開始できません");
    const auto frame = session.take_latest_image();
    if (!frame) throw std::runtime_error("描画結果を取得できません");
    cuda::synchronize_event(frame->completion_event());
    renderer::RGB32f pixel{};
    cuda::copy_device_to_host(std::as_writable_bytes(std::span(&pixel, 1)), frame->image().memory);
    return pixel;
}

void check_both(renderer::RGB32f pixel, double expected)
{
    if (!(expected > 0 && std::abs(pixel.r - expected) < 0.02 * expected
            && pixel.g == 0 && std::abs(pixel.b - expected) < 0.02 * expected))
    {
        std::cerr << "Expected (" << expected << ", 0, " << expected << "), got ("
                  << pixel.r << ", " << pixel.g << ", " << pixel.b << ")\n";
        throw std::runtime_error("重なる二つの光源の積分が一致しません");
    }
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
    const double expected = reference();
    check_both(render(session), expected);

    // 同じ配置を明示光源で描く．赤は矩形，青は頂点列から指定する．
    auto receiver = make_scene();
    receiver.geometry.instances.resize(1);
    receiver.geometry.meshes.resize(1);
    receiver.materials.resize(1);
    options.lights = {
        {.id = "red", .type = pl::LightShape::rectangle, .center = {0, 0, 1},
         .half_u = {1, 0, 0}, .half_v = {0, -1, 0}, .radiance = {1, 0, 0}},
        {.id = "blue", .type = pl::LightShape::polygon,
         .vertices = {{-2, -2, 2}, {-2, 2, 2}, {2, 2, 2}, {2, -2, 2}}, .radiance = {0, 0, 1}}
    };
    pl::RenderSession polygons(cuda::get_device(0), pl::module_path(u8"" RENDERER_MODULE_DIRECTORY),
        std::move(receiver), options);
    check_both(render(polygons), expected);

    // 対角線で半分に切った緑の三角形．法線方向から見た積分は対称性により半分．
    options.lights = {{.id = "green", .type = pl::LightShape::triangle,
        .vertices = {{-1, -1, 1}, {-1, 1, 1}, {1, 1, 1}}, .radiance = {0, 1, 0}}};
    polygons.set_lights(options.lights);
    const auto half = render(polygons);
    if (!(half.r == 0 && std::abs(half.g - 0.5 * expected) < 0.01 * expected && half.b == 0))
        throw std::runtime_error("光源更新後の三角形の積分が一致しません");

    // カメラからは手前の光源が見える．片面光源の裏は黒，両面なら発光する．
    options.camera.pose.target = {0, 0, 2};
    polygons.set_camera(options.camera);
    options.lights = {{.id = "panel", .center = {0, 0, 1}, .half_u = {1, 0, 0},
        .half_v = {0, 1, 0}, .radiance = {1, 2, 3}}};
    polygons.set_lights(options.lights);
    const auto back = render(polygons);
    options.lights[0].two_sided = true;
    polygons.set_lights(options.lights);
    const auto both = render(polygons);
    if (back.r != 0 || back.g != 0 || back.b != 0 || both.r != 1 || both.g != 2 || both.b != 3)
        throw std::runtime_error("カメラから見た発光面の表裏が一致しません");
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}