#include <renderer/simple_raytracer/render_session.hpp>
#include <renderer/bsdf/eon.hpp>
#include <renderer/bsdf/metallic_roughness.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/event.hpp>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
namespace rt = renderer::simple_raytracer;
namespace cuda = cuda_driver_wrapper;
using namespace cuda_render_math;
using renderer::scene::Scene;
using renderer::RGB32f;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

rt::SessionOptions options()
{
    rt::SessionOptions result;
    result.extent = {1, 1};
    result.camera.pose = {{0, 0, 0.25f}, {0, 0, 0}, {0, 1, 0}};
    result.camera.projection = renderer::camera::Orthographic{1};
    result.visualization = rt::Visualization::direct_lighting;
    result.direct.light_samples = 65536;
    result.direct.seed = 19;
    result.optix_validation = true;
    return result;
}

void append_panel(renderer::scene::TriangleMesh& mesh, float z, float half_width)
{
    const auto first = static_cast<std::uint32_t>(mesh.positions.size());
    mesh.positions.insert(mesh.positions.end(), {
        {-half_width, -half_width, z}, {half_width, -half_width, z},
        {half_width, half_width, z}, {-half_width, half_width, z}});
    // -Z 向き．camera は受光面と発光面の間にある．
    mesh.triangles.push_back({first, first + 2, first + 1});
    mesh.triangles.push_back({first, first + 3, first + 2});
}

Scene scene(bool self_occluder = false, bool second_on = false)
{
    Scene result;
    result.materials[0].reflectance = {0.6f, 0.4f, 0.2f};
    renderer::scene::Material emitter;
    emitter.name = "Panel";
    emitter.reflectance = {};
    emitter.emission = {3, 2, 1};
    result.materials.push_back(emitter);
    auto second = emitter;
    if (!second_on) second.emission = {};
    result.materials.push_back(second);
    result.geometry.meshes.push_back({
        .positions = {{-4, -3, 0}, {4, -3, 0}, {0, 5, 0}}, .triangles = {{0, 1, 2}}});
    renderer::scene::TriangleMesh light;
    append_panel(light, 1, 1);
    if (self_occluder) append_panel(light, 0.5f, 1.5f);
    result.geometry.meshes.push_back(std::move(light));
    result.geometry.instances.push_back({.mesh_index = 0, .material_index = 0});
    result.geometry.instances.push_back({.mesh_index = 1, .material_index = 1});
    renderer::scene::MeshInstance right{.mesh_index = 1, .material_index = 2};
    right.object_to_world.translation = {3, 0, 0};
    result.geometry.instances.push_back(right);
    return result;
}

RGB32f render(rt::RenderSession& session)
{
    require(session.try_advance(), "Direct-lighting render was rejected");
    const auto frame = session.take_latest_image();
    require(frame.has_value(), "Direct-lighting frame is missing");
    cuda::synchronize_event(frame->completion_event());
    RGB32f value{};
    cuda::copy_device_to_host(std::as_writable_bytes(std::span(&value, 1)), frame->image().memory);
    require(std::isfinite(value.r) && std::isfinite(value.g) && std::isfinite(value.b), "Non-finite radiance");
    return value;
}

// シェーダやサンプリング実装を呼ばず，平行な矩形の面積積分を独立に数値評価する．
double reference_integral(double height, double half_width, double center_x = 0)
{
    constexpr unsigned int resolution = 512;
    const double step = 2 * half_width / resolution;
    double sum = 0;
    for (unsigned int y = 0; y < resolution; ++y)
        for (unsigned int x = 0; x < resolution; ++x)
        {
            const double px = center_x - half_width + (x + 0.5) * step;
            const double py = -half_width + (y + 0.5) * step;
            const double r2 = px * px + py * py + height * height;
            sum += height * height / (r2 * r2);
        }
    return sum * step * step;
}

void compare(RGB32f actual, double integral)
{
    const auto close = [integral](float value, double reflectance, double emission)
    {
        const double expected = reflectance * emission * integral / std::numbers::pi_v<double>;
        return std::abs(value - expected) <= 0.02 * expected + 1e-5;
    };
    require(close(actual.r, 0.6, 3) && close(actual.g, 0.4, 2) && close(actual.b, 0.2, 1),
        "Direct illumination differs from an independent area integral by more than 2 percent");
}

void check_lights(CUdevice device, const std::filesystem::path& module)
{
    auto settings = options();
    settings.visualization = rt::Visualization::mesh_id;
    rt::RenderSession session(device, module, scene(), settings);
    require(session.statistics().light_table_builds == 0 && session.statistics().light_table_bytes == 0,
        "Geometry visualization allocated light distributions");
    static_cast<void>(render(session));
    session.set_visualization(rt::Visualization::direct_lighting);
    const auto first = render(session);
    compare(first, reference_integral(1, 1));
    require(session.statistics().light_count == 1, "An extinguished panel became a light");
    session.set_visualization(rt::Visualization::shading_normal);
    session.set_visualization(rt::Visualization::direct_lighting);
    const auto repeated = render(session);
    require(first.r == repeated.r && first.g == repeated.g && first.b == repeated.b,
        "A fixed seed and unchanged scene must reproduce the same sample estimate");
    const auto stats = session.statistics();
    require(stats.light_table_builds == 1 && stats.gas_builds == 2 && stats.ias_builds == 1
        && stats.pipeline_builds == 1, "Mode changes rebuilt shared geometry or light tables");

    rt::RenderSession two(device, module, scene(false, true), options());
    compare(render(two), reference_integral(1, 1) + reference_integral(1, 1, 3));
    require(two.statistics().light_count == 2, "Two emissive instances were not sampled separately");
}

void check_self_occlusion(CUdevice device, const std::filesystem::path& module)
{
    // 二つの面が同一メッシュ・同一配置に属する．手前の面で奥の面は完全に遮られる．
    auto source = scene(true);
    source.geometry.instances.pop_back();
    rt::RenderSession shadows(device, module, source, options());
    compare(render(shadows), reference_integral(0.5, 1.5));
    auto settings = options();
    settings.direct.shadows = false;
    rt::RenderSession unshadowed(device, module, std::move(source), settings);
    compare(render(unshadowed), reference_integral(0.5, 1.5) + reference_integral(1, 1));
}

void check_alpha_mask(CUdevice device, const std::filesystem::path& module,
    const std::filesystem::path& image)
{
    // 発光面と同じメッシュの非発光インスタンスを，受光面と光源の中間に置く．
    auto source = scene();
    source.geometry.instances[2].object_to_world.translation = {0, 0, -0.5f};
    source.geometry.meshes[1].texcoords = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    auto& panel = source.materials[2];
    panel.base_color_texture = image;

    const auto check = [&](bool transparent)
    {
        auto settings = options();
        rt::RenderSession session(device, module, source, settings);
        const auto reflected = render(session);
        if (transparent) compare(reflected, reference_integral(1, 1));
        else require(reflected.r == 0 && reflected.g == 0 && reflected.b == 0,
            "A shadow ray passed through the blocking panel");

        // 同じ遮蔽面をカメラから直接見る．
        settings.camera.pose.target = {0, 0, 1};
        session.set_camera(settings.camera);
        const auto visible = render(session);
        const float scale = transparent ? 1.0f : 0.0f;
        require(visible.r == 3 * scale && visible.g == 2 * scale && visible.b == scale,
            "Primary ray alpha test disagrees with expected visibility");
    };
    check(false); // OPAQUE では画像のアルファ値を無視する．
    panel.alpha_mode = renderer::scene::AlphaMode::mask;
    panel.alpha = 0.5f;
    panel.alpha_cutoff = 0.1f;
    check(true); // 0.5 × 32/255 の積だけが閾値を下回る．
    panel.alpha_cutoff = 0.05f;
    check(false);
    panel.base_color_texture.clear();
    source.geometry.meshes[1].texcoords.clear();
    panel.alpha_cutoff = panel.alpha;
    check(false); // UV なし．閾値と等しい交点は残す．
}

void check_normal_map(CUdevice device, const std::filesystem::path& module,
    const std::filesystem::path& image)
{
    auto source = scene();
    // MikkTSpace で生成した接線を X 軸の鏡映と拡大で変換する．T = -X，B = +Y，N = +Z．
    source.geometry.meshes[0].texcoords = {{0, 0}, {1, 0}, {0.5f, 1}};
    source.geometry.instances[0].object_to_world.linear(0, 0) = -2;
    auto& receiver = source.materials[0];
    receiver.source_file = image;
    receiver.textures.push_back({renderer::scene::TextureSemantic::normal, image.filename().string()});
    receiver.normal_scale = 0.75f;

    // rgba.png の RGB (64, 128, 255) を線形値で復号し，XY にだけ強度を掛ける．
    const auto n = normalize(vec3f{127 * receiver.normal_scale, receiver.normal_scale, 255});
    auto settings = options();
    settings.visualization = rt::Visualization::shading_normal;
    rt::RenderSession session(device, module, std::move(source), settings);
    const auto ns = render(session);
    const auto expected = n * 0.5f + vec3f{0.5f};
    require(length(vec3f{ns.r, ns.g, ns.b} - expected) < 1e-4f,
        "Incorrect mapped shading normal on a mirrored instance");
    session.set_visualization(rt::Visualization::geometric_normal);
    const auto ng = render(session);
    require(ng.r == 0.5f && ng.g == 0.5f && ng.b == 1, "Normal map changed the geometric normal");

    // 矩形光源全体が反射半球にあり，対称性により余弦の X，Y 成分の積分は 0 になる．
    session.set_visualization(rt::Visualization::direct_lighting);
    compare(render(session), n.z * reference_integral(1, 1));
}

void check_metallic_roughness(CUdevice device, const std::filesystem::path& module,
    const std::filesystem::path& image)
{
    // 法線・基底色マップがない場合も UV を参照し，別々の画像から RG にまとめる．
    auto source = scene();
    source.geometry.meshes[0].texcoords = {{0, 0}, {1, 0}, {0.5f, 1}};
    auto& m = source.materials[0];
    m.source_file = image;
    m.metallic_roughness = renderer::scene::MetallicRoughness{0.5f, 0.8f, 0.2f};
    m.textures = {{renderer::scene::TextureSemantic::metallic, image.filename().string(),
                    0, renderer::scene::TextureChannel::green},
                  {renderer::scene::TextureSemantic::roughness, "gray.jpg"}};
    auto settings = options();
    settings.visualization = rt::Visualization::metallic_roughness;
    rt::RenderSession session(device, module, std::move(source), settings);
    const auto value = render(session);
    const auto expected = vec3f{0.8f * 64, 0.2f * 64, 0.5f * 128} / 255.0f;
    require(length(vec3f{value.r, value.g, value.b} - expected) < 0.005f
        && session.statistics().light_table_builds == 0, "Incorrect metallic-roughness preview");
}

void check_metallic_roughness_lighting(CUdevice device, const std::filesystem::path& module,
    const std::filesystem::path& image)
{
    auto source = scene();
    // 受光点の UV は (0.5, 0.75)．上段の赤と緑の中点なので金属度と粗さの倍率は 0.5．
    // U は +Y，V は -X に沿う．基底色と法線にマップがなくても UV が必要になる．
    source.geometry.meshes[0].texcoords = {{0.3125f, 1}, {0.3125f, 0.5f}, {0.8125f, 0.75f}};
    auto& m = source.materials[0];
    m.reflectance = {}; // 基底色が黒でも誘電体の光沢反射は残る
    m.source_file = image;
    m.metallic_roughness = renderer::scene::MetallicRoughness{0.5f, 0.6f, 1.0f};
    m.textures = {{renderer::scene::TextureSemantic::metallic, "orientation.png",
                    0, renderer::scene::TextureChannel::green},
                  {renderer::scene::TextureSemantic::roughness, "orientation.png"}};

    // 異方性の軸の取り違えを検出できるよう，光源を +X 側に寄せる．
    constexpr float center = 0.75f, half_width = 0.125f;
    auto& panel = source.geometry.instances[1].object_to_world;
    panel.linear(0, 0) = panel.linear(1, 1) = half_width;
    panel.translation.x = center;
    auto settings = options();
    settings.direct.light_samples = 4096;
    rt::RenderSession session(device, module, std::move(source), settings);
    const auto actual = render(session);

    // 光源を中点格子で面積積分する．局所座標は (Y, -X, Z)，両面の余弦は 1 / r．
    const renderer::bsdf::MetallicRoughness material{{}, 0.25f, {0.3f, 0.5f}};
    constexpr int n = 32;
    constexpr float step = 2 * half_width / n;
    vec3f sum{};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            const float x = center - half_width + (static_cast<float>(i) + 0.5f) * step;
            const float y = -half_width + (static_cast<float>(j) + 0.5f) * step;
            const vec3f delta{y, -x, 1};
            const float r2 = dot(delta, delta);
            sum += material.eval({0, 0, 1}, normalize(delta), renderer::bsdf::TransportMode::radiance)
                / (r2 * r2);
        }
    const auto expected = cwise_mul(sum, vec3f{3, 2, 1}) * (step * step);
    require(length(vec3f{actual.r, actual.g, actual.b} - expected) < 0.02f * length(expected),
        "異方性 GGX の直接照明が粗さマップと接線方向を考慮した面積積分に一致しません");
}

void check_eon(CUdevice device, const std::filesystem::path& module)
{
    auto source = scene();
    auto& m = source.materials[0];
    m.eon_roughness = 0.8f;
    const renderer::bsdf::Eon material{m.reflectance, *m.eon_roughness};
    auto settings = options();
    // 出射方向を斜めにして投影の符号も検証する．カメラの中心レイは原点に当たる．
    settings.camera.pose.position = {0.1875f, 0, 0.25f};
    source.geometry.instances[1].object_to_world.translation.x = 0.5f;
    rt::RenderSession session(device, module, std::move(source), settings);
    const auto actual = render(session);

    constexpr int n = 64;
    constexpr float step = 2.0f / n;
    vec3f sum{};
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            const vec3f delta{(i + 0.5f) * step - 0.5f, (j + 0.5f) * step - 1.0f, 1};
            const float r2 = dot(delta, delta);
            sum += material.eval({0.6f, 0, 0.8f}, normalize(delta), renderer::bsdf::TransportMode::radiance)
                / (r2 * r2);
        }
    const auto expected = cwise_mul(sum, vec3f{3, 2, 1}) * (step * step);
    require(length(vec3f{actual.r, actual.g, actual.b} - expected) < 0.02f * length(expected),
        "EON の直接照明が CPU の面積積分に一致しません");
}

void check_mirror(CUdevice device, const std::filesystem::path& module)
{
    auto source = scene();
    source.materials[0].mirror = true;
    auto settings = options();
    settings.direct.light_samples = 1;
    rt::RenderSession session(device, module, source, settings);
    const auto reflected = render(session);
    require(length(vec3f{reflected.r, reflected.g, reflected.b} - vec3f{1.8f, 0.8f, 0.2f}) < 1e-5f,
        "完全鏡面に映る発光面の放射輝度が不正です");

    // 非発光の配置を鏡面と発光面の間に置く．カメラからは鏡面が見えたまま．
    source.geometry.instances[2].object_to_world.translation = {0, 0, -0.5f};
    rt::RenderSession blocked(device, module, std::move(source), settings);
    const auto dark = render(blocked);
    require(dark.r == 0 && dark.g == 0 && dark.b == 0, "完全鏡面の反射レイが遮蔽物を通過しました");
}

void check_emission(CUdevice device, const std::filesystem::path& module)
{
    auto source = scene();
    auto settings = options();
    settings.direct.light_samples = 1;
    settings.camera.pose.target = {0, 0, 1};
    rt::RenderSession front(device, module, source, settings);
    const auto le = render(front);
    require(le.r == 3 && le.g == 2 && le.b == 1, "Visible front-side emission changed");
    settings.camera.pose.position = {0, 0, 2};
    rt::RenderSession back(device, module, source, settings);
    const auto dark = render(back);
    require(dark.r == 0 && dark.g == 0 && dark.b == 0, "One-sided emitter radiated from its back");
    source.materials[1].two_sided_emission = true;
    rt::RenderSession both(device, module, source, settings);
    const auto reverse = render(both);
    require(reverse.r == 3 && reverse.g == 2 && reverse.b == 1, "Two-sided emission was lost");
    source.materials[1].two_sided_emission = false;
    source.geometry.instances[1].object_to_world.linear(2, 2) = -1;
    source.geometry.instances[1].object_to_world.translation.z = 2;
    rt::RenderSession mirrored(device, module, source, settings);
    const auto mirrored_le = render(mirrored);
    require(mirrored_le.r == 3 && mirrored_le.g == 2 && mirrored_le.b == 1,
        "Emission sidedness did not follow the inverse-transpose normal under reflection");

    // カメラから直接見る場合に加え，受光点からサンプルする経路でも表裏を確認する．
    rt::RenderSession reversed_light(device, module, source, options());
    const auto unlit = render(reversed_light);
    require(unlit.r == 0 && unlit.g == 0 && unlit.b == 0,
        "Sampling a mirrored one-sided emitter illuminated its back side");
    source.materials[1].two_sided_emission = true;
    rt::RenderSession two_sided_light(device, module, std::move(source), options());
    compare(render(two_sided_light), reference_integral(1, 1));
}

void check_rejection_and_empty_lights(CUdevice device, const std::filesystem::path& module)
{
    auto source = scene();
    source.materials[1].emission = {};
    rt::RenderSession no_lights(device, module, source, options());
    const auto black = render(no_lights);
    require(black.r == 0 && black.g == 0 && black.b == 0, "A scene without emission is not black");
    require(no_lights.statistics().light_count == 0 && no_lights.statistics().light_table_bytes == 0,
        "An empty light set allocated a device distribution");
    source.materials[0].requires_override = true;
    source.materials[0].import_diagnostic = "normal texture";
    auto settings = options();
    settings.visualization = rt::Visualization::mesh_id;
    rt::RenderSession debug(device, module, std::move(source), settings);
    bool rejected = false;
    try { debug.set_visualization(rt::Visualization::direct_lighting); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected && debug.visualization() == rt::Visualization::mesh_id,
        "Unsupported shading was silently approximated or changed the active mode");
    require(debug.statistics().light_table_builds == 0, "Rejected shading allocated light tables");
    static_cast<void>(render(debug));
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        require(argc == 2, "Expected the RGBA test image path");
        cuda::initialize_driver();
        const auto device = cuda::get_device(0);
        const auto module = rt::module_path(u8"" RENDERER_MODULE_DIRECTORY);
        check_lights(device, module);
        check_self_occlusion(device, module);
        const auto image = std::filesystem::absolute(argv[1]).lexically_normal();
        check_alpha_mask(device, module, image);
        check_normal_map(device, module, image);
        check_metallic_roughness(device, module, image);
        check_metallic_roughness_lighting(device, module, image);
        check_eon(device, module);
        check_mirror(device, module);
        check_emission(device, module);
        check_rejection_and_empty_lights(device, module);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
