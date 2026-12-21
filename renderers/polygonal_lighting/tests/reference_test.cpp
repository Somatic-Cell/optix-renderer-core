#include <renderer/bsdf/eon.hpp>
#include <renderer/polygonal_lighting/render_session.hpp>
#include <renderer/polygonal_lighting/kt_lut.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/event.hpp>

#include <cmath>
#include <iostream>
#include <numbers>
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

void check_medium(renderer::scene::Scene source, pl::SessionOptions options)
{
    if (!pl::detail::kt_lut_available()) return;
    // z=0 の受光面で一次レイが止まり，その手前の長さ 0.25 だけを積分する．
    options.lights.resize(1);
    options.medium = pl::MediumSettings{.sigma_t = {0.3f, 0.3f, 0.3f}, .albedo = {1, 1, 1},
        .g = -0.5f, .miss_distance = 10, .volume_only = true};
    options.method = pl::Method::kt2025;
    pl::RenderSession session(cuda::get_device(0), pl::module_path(u8"" RENDERER_MODULE_DIRECTORY),
        std::move(source), options);
    const auto analytic = render(session);
    session.set_method(pl::Method::reference);
    const auto mc = render(session);
    // HG 位相関数のフィット誤差と光源側透過率の近似誤差は一致を要求しない．
    if (!(analytic.r > 0 && analytic.r < 0.075f && mc.r > 0 && mc.r < 0.075f
        && analytic.g == 0 && analytic.b == 0 && mc.g == 0 && mc.b == 0))
        throw std::runtime_error("単一散乱の積分範囲または光源色が不正です");
}

void check_switch(renderer::scene::Scene source, pl::SessionOptions options)
{
    source.materials[0].eon_roughness.reset();
    source.materials[0].metallic_roughness = renderer::scene::MetallicRoughness{.metallic = 1.0f};
    options.lights.resize(1);
    options.sampling.samples_per_light = 1;
    options.ggx_diffuse = pl::GgxDiffuse::lambert;
    options.progressive = true;
    options.timing = true;
    pl::RenderSession session(cuda::get_device(0), pl::module_path(u8"" RENDERER_MODULE_DIRECTORY),
        std::move(source), options);
    const auto first = render(session);
    session.set_camera(options.camera);
    const auto second = render(session);
    session.wait_idle();
    if (session.accumulated_samples_per_light() != 2 || !session.last_gpu_ms()
        || !(first.r > 0 && second.r > 0 && first.r != second.r))
        throw std::runtime_error("静止中の累積または GPU 計測に失敗しました");

    session.set_method(pl::Method::ltc);
    if (session.accumulated_samples_per_light() || session.last_gpu_ms())
        throw std::runtime_error("手法変更前の標本数または GPU 時間が残っています");
    const auto value = render(session);
    // 正面，粗さ 1 の公開 LUT の端点．逆変換で正方形の高さだけが変わる．
    constexpr double height = 1.1279296875;
    constexpr double amplitude = 0.4 * 0.306884765625 + 0.6 * 0.000033974647521972656;
    const double s = 1.0 / std::sqrt(1 + height * height);
    const double expected = amplitude * 4 * s * std::atan(s) / std::numbers::pi;
    if (!(std::abs(value.r - expected) < 1e-5 && value.g == 0 && value.b == 0))
        throw std::runtime_error("公開 LUT の正面の積分が一致しません");

    session.set_method(pl::Method::reference);
    if (render(session).r != first.r || session.accumulated_samples_per_light() != 1)
        throw std::runtime_error("手法変更後の初回標本が一致しません");
    options.camera.pose.position.x += 0.1f;
    session.set_camera(options.camera);
    if (session.accumulated_samples_per_light())
        throw std::runtime_error("カメラ移動で累積がリセットされません");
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
    check_switch(receiver, options);
    check_medium(receiver, options);
    pl::RenderSession polygons(cuda::get_device(0), pl::module_path(u8"" RENDERER_MODULE_DIRECTORY),
        std::move(receiver), options);
    check_both(render(polygons), expected);
    // 既存の EON 受光面で，両近似の raygen を経由して MC に戻る．
    polygons.set_method(pl::Method::cltc);
    const auto cltc = render(polygons);
    polygons.set_method(pl::Method::cltc_uniform);
    const auto mixture = render(polygons);
    if (!(cltc.r > 0 && cltc.g == 0 && std::abs(cltc.r - cltc.b) < 1e-5f
        && mixture.r > 0 && mixture.g == 0 && std::abs(mixture.r - mixture.b) < 1e-5f
        && std::abs(mixture.r - cltc.r) > 1e-6f))
        throw std::runtime_error("CLTC 切り替え後の色または光源の対称性が一致しません");
    polygons.set_method(pl::Method::reference);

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