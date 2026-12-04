#include <renderer/app_support/cli.hpp>
#include <renderer/app_support/gpu_device.hpp>
#include <renderer/app_support/render_cli_image.hpp>
#include <renderer/direct_lighting/config.hpp>
#include <renderer/direct_lighting/render_session.hpp>
#include <renderer/image_processing/output_transform.hpp>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <utility>

namespace
{

int render_image(const std::filesystem::path& config_path, const std::filesystem::path& module_directory)
{
    namespace dl = renderer::direct_lighting;
    auto config = dl::load_render_config(config_path);
    const auto device = renderer::app_support::initialize_cli_device(config.device, module_directory, std::cout);

    dl::SessionOptions options;
    options.extent = config.extent;
    options.camera = config.camera;
    options.model_path = std::move(config.scene.model_path);
    options.lighting = std::move(config.lighting);
    options.frame_slots = 1;
    options.optix_validation = config.device.optix_validation;
    dl::RenderSession session(device, dl::module_path(module_directory), options);
    renderer::app_support::render_cli_image(session,
        renderer::image_processing::output_transform_module_path(module_directory), config.output, std::cout);
    return EXIT_SUCCESS;
}

} // namespace

int RENDERER_CLI_ENTRY_POINT(int argc, std::filesystem::path::value_type** argv)
{
    return renderer::app_support::run_cli(
        argc, argv, "direct_lighting_cli", u8"" RENDERER_MODULE_DIRECTORY, render_image);
}
