#include "../src/scene_preparation.hpp"
#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/scene_io/build_scene.hpp>
#include <nlohmann/json.hpp>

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
} // namespace

int main(int argc, char** argv)
try
{
    if (argc != 2) throw std::invalid_argument("Expected the EON scene path");
    const auto config = pl::load_render_config(argv[1]);
    nlohmann::json document(config);
    auto scene = renderer::scene_io::build_scene(document.get<pl::RenderConfig>().scene);
    if (pl::detail::prepare_scene(scene).size() != 1)
        throw std::runtime_error("EON シーンの発光面が一つになりません");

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