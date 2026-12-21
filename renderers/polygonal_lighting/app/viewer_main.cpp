#include <renderer/app_support/cli.hpp>
#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/polygonal_lighting/viewer_application.hpp>

#include <filesystem>

#ifndef RENDERER_MODULE_DIRECTORY
#error RENDERER_MODULE_DIRECTORY must be supplied by the build system
#endif

int RENDERER_CLI_ENTRY_POINT(int argc, std::filesystem::path::value_type** argv)
{
    return renderer::app_support::run_cli(
        argc, argv, "polygonal_lighting_viewer", u8"" RENDERER_MODULE_DIRECTORY,
        [](const std::filesystem::path& config_path, const std::filesystem::path& module_directory)
        {
            const auto config = renderer::polygonal_lighting::load_render_config(config_path);
            return renderer::render_viewer::run(
                renderer::polygonal_lighting::make_viewer_application(config, module_directory));
        });
}