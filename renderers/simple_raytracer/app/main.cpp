#include <renderer/app_support/cli.hpp>
#include <renderer/app_support/gpu_device.hpp>
#include <renderer/image_export/rgb8_export_job.hpp>
#include <renderer/image_processing/output_transform.hpp>
#include <renderer/simple_raytracer/config.hpp>
#include <renderer/simple_raytracer/render_session.hpp>
#include <cuda_driver_wrapper/stream.hpp>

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
    namespace cuda = cuda_driver_wrapper;
    namespace processing = renderer::image_processing;
    namespace output = renderer::image_export;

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

    const auto device = renderer::app_support::initialize_cli_device(config.device, module_directory, std::cout);
    rt::SessionOptions options;
    options.extent = config.renderer.extent;
    options.camera = config.camera;
    options.model_path = config.scene.model_path;
    options.visualization = config.renderer.visualization;
    options.frame_slots = 1;
    options.optix_validation = config.device.optix_validation;
    rt::RenderSession session(device, scene_module, options);

    cuda::Stream output_stream(session.context());
    processing::OutputTransform transform(session.context(), output_module);
    if (!session.try_advance()) throw std::logic_error("First render has no free slot");
    auto frame = session.take_latest_image();
    if (!frame) throw std::logic_error("Submitted render has no image");

    output::RGB8ExportJob export_job(transform, output_stream,
        config.renderer.extent.width, config.renderer.extent.height);
    export_job.submit(frame->image(), frame->completion_event(), config.output.transform);
    export_job.wait();
    if (!config.output.path.parent_path().empty())
        std::filesystem::create_directories(config.output.path.parent_path());
    output::write_export_image(config.output, export_job.view());

    std::cout << "Saved: " << std::filesystem::absolute(config.output.path) << " ("
        << config.renderer.extent.width << " x " << config.renderer.extent.height
        << ", RGB8, exposure EV: " << config.output.transform.exposure_ev.value() << ")\n";
    return EXIT_SUCCESS;
}

} // namespace

int RENDERER_CLI_ENTRY_POINT(int argc, std::filesystem::path::value_type** argv)
{
    return renderer::app_support::run_cli(
        argc, argv, "simple_raytracer_cli", u8"" RENDERER_MODULE_DIRECTORY, render_image);
}
