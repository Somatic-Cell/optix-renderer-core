#include <renderer/app_support/cli.hpp>
#include <renderer/app_support/gpu_device.hpp>
#include <renderer/app_support/render_cli_image.hpp>
#include <renderer/image_processing/output_transform.hpp>
#include <renderer/simple_raytracer/config.hpp>
#include <renderer/simple_raytracer/render_session.hpp>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#ifndef RENDERER_MODULE_DIRECTORY
#error RENDERER_MODULE_DIRECTORY must be supplied by the build system
#endif

namespace
{

int render_image(
    const std::filesystem::path& config_path,
    const std::filesystem::path& module_directory
)
{
    namespace rt = renderer::simple_raytracer;
    namespace processing = renderer::image_processing;

    const auto config = rt::load_render_config(config_path);
    const auto scene_module = rt::module_path(module_directory);
    const auto output_module = processing::output_transform_module_path(module_directory);

    if(
        !std::filesystem::is_regular_file(scene_module)
        || !std::filesystem::is_regular_file(output_module)
    )
    {
        throw std::runtime_error("GPU module file not found; build simple raytracer cli or specify --modules DIRECTORY");
    }

    const auto device = renderer::app_support::initialize_cli_device(
            config.device, 
            module_directory, 
            std::cout
        );
    
    rt::SessionOptions options;
    
    options.extent      = config.renderer.extent;
    options.camera      = config.camera;
    options.visualization = config.renderer.visualization;
    options.direct      = config.renderer.direct;
    options.frame_slots = 1;
    options.optix_validation = config.device.optix_validation;
    
    rt::RenderSession session(
        device, 
        scene_module, 
        rt::build_render_scene(config.scene),
        options
    );

    renderer::app_support::render_cli_image(session, output_module, config.output, std::cout);
    return EXIT_SUCCESS;
}

} // namespace

int RENDERER_CLI_ENTRY_POINT(int argc, std::filesystem::path::value_type** argv)
{
    return renderer::app_support::run_cli(
        argc, argv, "simple_raytracer_cli", u8"" RENDERER_MODULE_DIRECTORY, render_image);
}
