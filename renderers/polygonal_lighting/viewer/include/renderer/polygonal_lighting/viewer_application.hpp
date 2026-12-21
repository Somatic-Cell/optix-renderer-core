#pragma once

#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/polygonal_lighting/render_session.hpp>
#include <renderer/render_viewer/application.hpp>
#include <renderer/render_viewer/session_frame_source.hpp>
#include <renderer/scene_io/build_scene.hpp>
#include <cuda_driver_wrapper/device.hpp>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::polygonal_lighting
{
[[nodiscard]] inline render_viewer::Application make_viewer_application(
    const RenderConfig& config, const std::filesystem::path& module_directory)
{
    render_viewer::Application application;
    application.title = "Polygonal lighting (unshadowed)";
    application.module_directory = module_directory;
    application.display = config.output.transform;

    SessionOptions options;
    options.extent = config.renderer.extent;
    options.camera = config.camera;
    options.sampling = config.renderer.sampling;
    options.lights = config.lights;
    options.frame_slots = 2;
    options.optix_validation = config.device.optix_validation;

    application.create_source = [options, scene_settings = config.scene, ordinal = config.device.ordinal](
        const render_viewer::LaunchEnvironment& environment, const task_execution::TaskContext& task)
    {
        if (cuda_driver_wrapper::get_device(ordinal) != environment.device)
            throw std::invalid_argument("device.ordinal " + std::to_string(ordinal)
                + " does not match the CUDA device used by the OpenGL display; "
                  "choose the display GPU ordinal or use polygonal_lighting_cli");

        auto launch_options = options;
        launch_options.optix_validation = options.optix_validation || environment.validation;
        const auto report = [&task](std::string message)
        {
            task.cancellation_point();
            task.report(std::move(message));
        };

        // シーンの読み込みと構築は描画セッションを所有するワーカーで行う
        report("Loading scene");
        auto scene = scene_io::build_scene(scene_settings);
        task.cancellation_point();
        return std::make_unique<render_viewer::SessionFrameSource<RenderSession>>(
            environment.device, module_path(environment.module_directory),
            std::move(scene), launch_options, report);
    };
    return application;
}

} // namespace renderer::polygonal_lighting