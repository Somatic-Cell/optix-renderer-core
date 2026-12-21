#include "../src/scene_preparation.hpp"
#include "../device/polygon.hpp"
#include <renderer/polygonal_lighting/prepare_lights.hpp>
#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/scene_io/build_scene.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <iostream>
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
    check_polygons(std::filesystem::path(argv[1]).parent_path());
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