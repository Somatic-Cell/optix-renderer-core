#include <renderer/app_support/cli.hpp>
#include <renderer/app_support/gpu_device.hpp>
#include <renderer/app_support/render_cli_image.hpp>
#include <renderer/image_processing/output_transform.hpp>
#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/polygonal_lighting/render_session.hpp>
#include <renderer/scene_io/build_scene.hpp>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#ifndef RENDERER_MODULE_DIRECTORY
#error RENDERER_MODULE_DIRECTORY must be supplied by the build system
#endif

namespace
{
int render_image(const std::filesystem::path& config_path, const std::filesystem::path& module_directory)
{
    namespace pl = renderer::polygonal_lighting;
    const auto config = pl::load_render_config(config_path);
    const auto scene_module = pl::module_path(module_directory);
    const auto output_module = renderer::image_processing::output_transform_module_path(module_directory);
    // 線形 EXR では表示用の変換を通さない
    if (!std::filesystem::is_regular_file(scene_module)
        || (config.output.format == renderer::image_export::ImageFileFormat::png
            && !std::filesystem::is_regular_file(output_module)))
        throw std::runtime_error("GPU module file not found; build polygonal_lighting_cli or specify --modules");

    const auto device = renderer::app_support::initialize_cli_device(config.device, module_directory, std::cout);
    pl::SessionOptions options;
    options.extent = config.renderer.extent;
    options.camera = config.camera;
    options.sampling = config.renderer.sampling;
    options.lights = config.lights;
    options.frame_slots = 1;
    options.optix_validation = config.device.optix_validation;

    pl::RenderSession session(device, scene_module, renderer::scene_io::build_scene(config.scene), options);
    renderer::app_support::render_cli_image(session, output_module, config.output, std::cout);
    return EXIT_SUCCESS;
}
} // namespace

int RENDERER_CLI_ENTRY_POINT(int argc, std::filesystem::path::value_type** argv)
{
    return renderer::app_support::run_cli(
        argc, argv, "polygonal_lighting_cli", u8"" RENDERER_MODULE_DIRECTORY, render_image);
}
