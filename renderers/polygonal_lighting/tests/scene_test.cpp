#include "../src/scene_preparation.hpp"
#include "../device/polygon.hpp"
#include "../device/kt2025.hpp"
#include "../device/cltc.hpp"
#include <renderer/polygonal_lighting/prepare_lights.hpp>
#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/scene_io/build_scene.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace
{
namespace pl = renderer::polygonal_lighting;

template<class F>
void expect_invalid(F action, const char* message)
{
    try
    {
        action();
    }
    catch (const std::invalid_argument&)
    {
        return;
    }
    throw std::runtime_error(message);
}

void check_ltc(const std::filesystem::path& directory)
{
    // 設定だけを読み，外部の Sponza データには依存しない．
    auto config = pl::load_render_config(directory / "sponza_ltc.json");
    config.renderer.benchmark_frames = 17;
    const auto roundtrip = nlohmann::json(config).get<pl::RenderConfig>();
    if (roundtrip.renderer.method != pl::Method::ltc
        || roundtrip.renderer.ggx_diffuse != pl::GgxDiffuse::lambert
        || roundtrip.renderer.benchmark_frames != 17)
        throw std::runtime_error("LTC の設定を復元できません");

    const pl::LightSettings panel[] = {
        {.id = "panel", .type = pl::LightShape::rectangle, .center = {0, 0, 1},
         .half_u = {1, 0, 0}, .half_v = {0, -1, 0}, .radiance = {1, 1, 1}}
    };
    const auto lights = pl::prepare_lights(panel);
    // 赤は正方形の形態係数．緑は逆変換で余弦の軸を +X に向け，x >= 0 の部分を積分する．
    const pl::detail::LtcLobes lobes{{1, 0, 0}, {0, 1, 0}, {0, 1, -1, 0}};
    constexpr cuda_render_math::vec3f n{0, 0, 1};
    const auto value = pl::detail::integrate_ltc<true>(lights, {}, n, n, n, lobes);
    const auto half = pl::detail::integrate_ltc<false>(lights, {}, {1, 0, 0}, n, n, lobes);
    const double a = std::atan(1 / std::sqrt(2.0)) / std::numbers::pi;
    const double full = 2 * std::sqrt(2.0) * a;
    if (!(std::abs(value.x - full) < 1e-5 && std::abs(half.x - full / 2) < 1e-5
        && std::abs(value.y - (0.25 - a / std::sqrt(2.0))) < 1e-5))
        throw std::runtime_error("LTC の半球クリップ後の積分が一致しません");
}

void check_cltc(const std::filesystem::path& directory)
{
    // 外部モデルは不要．両設定の光源と手法を検証する．
    for (const auto* file : {"antinoos_portrait_cltc.json", "antinoos_sculptural_cltc.json"})
    {
        const auto config = pl::load_render_config(directory / file);
        const auto copy = nlohmann::json(config).get<pl::RenderConfig>();
        if (copy.renderer.method != config.renderer.method
            || copy.renderer.eon_comparison_samples != config.renderer.eon_comparison_samples)
            throw std::runtime_error("EON 比較設定を復元できません");
    }

    // 単位放射輝度の矩形．数値は論文 Listing 3, 4 の PDF を面積測度で
    // Gauss-Legendre 積分した値．左の矩形だけが CLTC の支持域をまたぐ．
    pl::LightSettings panel[] = {{.id = "panel", .center = {-3, 0, 1},
        .half_u = {2, 0, 0}, .half_v = {0, -0.5f, 0}, .radiance = {1, 1, 1}}};
    const renderer::bsdf::Eon white{{1, 1, 1}, 1};
    const cuda_render_math::vec3f n{0, 0, 1}, wo{std::sqrt(0.96f), 0, 0.2f};
    const auto check = [&](float x, float pure, float mixture)
    {
        panel[0].center.x = x;
        const auto lights = pl::prepare_lights(panel);
        const auto a = pl::detail::integrate_cltc<false>(lights, {}, n, n, wo, white);
        const auto b = pl::detail::integrate_cltc<true>(lights, {}, n, n, wo, white);
        if (!(std::abs(a.x - pure) < 2e-6f && std::abs(b.x - mixture) < 2e-6f))
            throw std::runtime_error("CLTC の面光源積分が PDF の数値積分と一致しません");
    };
    check(-3, 0.01253068f, 0.01571405f);
    check( 3, 0.08970867f, 0.08457872f);
}

void check_kt(const std::filesystem::path& directory)
{
    using namespace pl::detail;
    const auto horizon = pl::load_render_config(directory / "kt_horizon.json");
    if (!horizon.medium || !horizon.medium->volume_only || horizon.lights.size() != 1)
        throw std::runtime_error("KT の境界確認用の設定が不正です");
    const auto config = pl::load_render_config(directory / "sponza_kt2025.json");
    const auto copy = nlohmann::json(config).get<pl::RenderConfig>();
    if (!copy.medium || copy.medium->g != config.medium->g || copy.medium->quadrature != config.medium->quadrature)
        throw std::runtime_error("媒質を復元できません");
    auto m = *copy.medium;
    m.quadrature_intervals = 0;
    expect_invalid([&] { pl::validate_medium(m, pl::Method::kt2025, true); }, "区間数 0 が受理されました");

    // 単位変換で，正八面体の一面は Ω = π/2，余弦・逆余弦とも積分値は 1/4．
    const KtLobe identity{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, 1.0f};
    constexpr cuda_render_math::vec3f x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
    if (!(std::abs(kt_lobe<true>(identity, x, y, z) - 0.25f) < 1e-6f
        && std::abs(kt_lobe<false>(identity, x, y, z) - 0.25f) < 1e-6f))
        throw std::runtime_error("位相関数の基底の積分が一致しません");
    if (!kt_lut_available()) return;

    // |g|=0.5 は 63,64 番の中間．負の g の上半球が，正の g で下半球に移る．
    const auto positive = prepare_kt_fit(0.5f);
    const auto negative = prepare_kt_fit(-0.5f);
    const auto a = x + z, b = y + z, c = z - x - y;
    const auto forward = kt_phase_integral(positive, 0.5f, -a, -b, -c);
    const auto backward = kt_phase_integral(positive, 0.5f, a, b, c);
    const auto reflected = kt_phase_integral(negative, -0.5f, -a + 2.0f*z, -b + 2.0f*z, -c + 2.0f*z);
    if (!(std::abs(positive.lower.amplitude - 0.830363065f) < 1e-6f && forward > backward
        && std::abs(forward - reflected) < 1e-5f))
        throw std::runtime_error("HG の表引きまたは上下半球の対応が一致しません");
}

void check_polygons(const std::filesystem::path& directory)
{
    const auto config = pl::load_render_config(directory / "eon_shapes.json");
    const nlohmann::json document(config);
    auto settings = document.get<pl::RenderConfig>().lights;
    const auto table = pl::prepare_lights(settings);
    if (table.count != 3 || table.lights[0].count != 3 || !table.lights[1].rectangle
        || table.lights[2].count != 5 || std::abs(table.lights[0].area - 0.4f) > 1e-6f
        || std::abs(table.lights[1].area - 0.49f) > 1e-6f
        || std::abs(table.lights[2].area - 0.552f) > 1e-6f)
        throw std::runtime_error("光源の外周または面積が一致しません");
    auto source = renderer::scene_io::build_scene(config.scene);
    if (!pl::detail::prepare_scene(source, true).empty())
        throw std::runtime_error("明示光源が発光メッシュとしても登録されました");

    // 五角形の扇形分割は面積が均等でない．各 CDF 区間の確率と逆 PDF を照合する．
    const auto& light = table.lights[2];
    const auto* v = table.vertices + light.first;
    for (unsigned int i = 2; i < light.count; ++i)
    {
        const auto mid = (v[i - 1].cdf + v[i].cdf) * 0.5f;
        const auto sample = pl::detail::sample_polygon(light, v, {mid, 0.5f});
        const auto a = v[i - 1].position - v[0].position;
        const auto b = v[i].position - v[0].position;
        const auto area = 0.5f * length(cross(a, b));
        if (std::abs(sample.inverse_pdf * (v[i].cdf - v[i - 1].cdf) - area) > 1e-6f
            || length(sample.point - (v[0].position + (a + b) * std::sqrt(0.125f))) > 1e-5f)
            throw std::runtime_error("五角形の面積標本が一致しません");
    }

    auto& polygon = settings.back().vertices;
    polygon[2].y += 0.1f;
    const auto prepare = [&] { static_cast<void>(pl::prepare_lights(settings)); };
    expect_invalid(prepare, "非平面の光源が受理されました");
    polygon[2] = {1.1f, 0.7f, 0};
    expect_invalid(prepare, "凹多角形の光源が受理されました");
}
} // namespace

int main(int argc, char** argv)
try
{
    if (argc != 2) throw std::invalid_argument("Expected the EON scene path");
    const auto directory = std::filesystem::path(argv[1]).parent_path();
    check_polygons(directory);
    check_ltc(directory);
    check_kt(directory);
    check_cltc(directory);
    const auto config = pl::load_render_config(argv[1]);
    nlohmann::json document(config);
    auto scene = renderer::scene_io::build_scene(document.get<pl::RenderConfig>().scene);
    if (pl::detail::prepare_scene(scene).size() != 1)
        throw std::runtime_error("EON シーンの発光面が一つになりません");

    expect_invalid([&] { static_cast<void>(pl::detail::prepare_scene(scene, true)); },
        "明示光源と発光メッシュの混在が受理されました");
    const auto parse = [&] { static_cast<void>(document.get<pl::RenderConfig>()); };
    document["renderer"]["shadows"] = false;
    expect_invalid(parse, "shadows は false でも指定できません");
    document["renderer"].erase("shadows");
    document["renderer"]["samples_per_light"] = 0;
    expect_invalid(parse, "標本数 0 が受理されました");

    auto mirror = scene;
    bool found = false;
    for (const auto& instance : mirror.geometry.instances)
    {
        auto& material = mirror.materials.at(instance.material_index);
        if (!material.eon_roughness) continue;
        material.eon_roughness.reset();
        material.mirror = true;
        found = true;
    }
    if (!found) throw std::runtime_error("EON の受光面がありません");
    expect_invalid([&] { static_cast<void>(pl::detail::prepare_scene(mirror)); },
        "完全鏡面が受理されました");

    for (auto& material : scene.materials) material.emission = {};
    expect_invalid([&] { static_cast<void>(pl::detail::prepare_scene(scene)); },
        "光源のないシーンが受理されました");
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}