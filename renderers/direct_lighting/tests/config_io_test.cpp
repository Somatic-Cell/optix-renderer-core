#include <renderer/direct_lighting/config.hpp>
#include <renderer/app_support/cli.hpp>
#include <renderer/config_io/json_document.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace
{
using renderer::direct_lighting::RenderConfig;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void require_invalid(const nlohmann::json& document, const char* message)
{
    try
    {
        static_cast<void>(document.get<RenderConfig>());
    }
    catch (const std::invalid_argument&)
    {
        return;
    }
    throw std::runtime_error(message);
}

void test_config(const std::filesystem::path& path)
{
    const auto config = renderer::direct_lighting::load_render_config(path);
    require(config.lighting.lights.size() == 2, "Expected two emitters in the demo");
    require(config.lighting.lights[0].color.x > config.lighting.lights[0].color.z
        && config.lighting.lights[1].color.x < config.lighting.lights[1].color.z,
        "Expected warm and cool emitters");
    const auto absolute = std::filesystem::absolute(path);
    const auto document = renderer::config_io::load_json_document(absolute);
    const auto output = document.at("output").at("path").get<std::string>();
    require(config.output.path == (absolute.parent_path() / output).lexically_normal(),
        "Output path is relative to the config directory");

    // 配列の個数，無効化した光源の元の放射輝度，64 bit seed を往復できる．
    auto edited = document;
    edited["lights"].erase(edited["lights"].begin());
    edited["lights"][0]["enabled"] = false;
    edited["renderer"]["seed"] = (std::numeric_limits<std::uint64_t>::max)();
    const auto decoded = edited.get<RenderConfig>();
    const nlohmann::json encoded = decoded;
    require(encoded.at("lights").size() == 1 && !encoded.at("lights")[0].at("enabled").get<bool>()
        && encoded.at("lights")[0].at("radiance_scale") == edited.at("lights")[0].at("radiance_scale"),
        "Editing a light did not survive the round trip");
    require(encoded.at("renderer").at("seed") == edited.at("renderer").at("seed"), "Seed lost precision");
    require(nlohmann::json(encoded.get<RenderConfig>()) == encoded, "Second round trip changed values");

    auto invalid = document;
    invalid["lights"][0]["half_v"] = invalid["lights"][0]["half_u"];
    require_invalid(invalid, "Accepted parallel emitter axes");
    invalid = document;
    invalid["renderer"]["light_samples"] = 0;
    require_invalid(invalid, "Accepted zero samples");
    invalid = document;
    invalid["material"]["reflectance"][0] = 1.1;
    require_invalid(invalid, "Accepted reflectance above one");
    invalid = document;
    invalid["lights"][1]["color"] = {1, 2};
    require_invalid(invalid, "Accepted a malformed color");
}

} // namespace

int RENDERER_CLI_ENTRY_POINT(int argc, std::filesystem::path::value_type** argv)
{
    try
    {
        require(argc == 2, "Expected the example config path");
        test_config(argv[1]);
        return EXIT_SUCCESS;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Direct-lighting config test failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
}
