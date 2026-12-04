#pragma once

#include <renderer/render_viewer/application.hpp>
#include <renderer/render_viewer/session_frame_source.hpp>
#include <renderer/simple_raytracer/config.hpp>
#include <renderer/simple_raytracer/render_session.hpp>
#include <cuda_driver_wrapper/device.hpp>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::simple_raytracer
{

namespace detail
{
class SimpleRaytracerFrameSource final : public render_viewer::SessionFrameSource<RenderSession>
{
public:
    using SessionFrameSource::SessionFrameSource;

    [[nodiscard]] render_viewer::SourceInfo info() const override
    {
        auto result = SessionFrameSource::info();
        result.visualization_names = {"Mesh ID", "Geometric normal"};
        result.visualization_index = static_cast<std::size_t>(session_.visualization());
        return result;
    }

    void set_visualization(std::size_t index) override
    {
        // ビューアは info() で公開した項目の番号を渡す．
        session_.set_visualization(static_cast<Visualization>(index));
    }
};
} // namespace detail

[[nodiscard]] inline render_viewer::Application make_viewer_application(
    const RenderConfig& config,
    const std::filesystem::path& module_directory)
{
    render_viewer::Application application;
    application.title = "Simple raytracer";
    application.module_directory = module_directory;
    application.display = config.output.transform;

    SessionOptions options;
    options.extent = config.renderer.extent;
    options.camera = config.camera;
    options.model_path = config.scene.model_path;
    options.visualization = config.renderer.visualization;
    options.frame_slots = 2;
    options.optix_validation = config.device.optix_validation;

    application.create_source = [options, ordinal = config.device.ordinal](
        const render_viewer::LaunchEnvironment& environment,
        const task_execution::TaskContext& task)
    {
        // 表示に使う CUDA デバイスは OpenGL コンテキストによって決まる
        // config と異なる場合は，指定を無視せず利用者へ知らせる
        if (cuda_driver_wrapper::get_device(ordinal) != environment.device)
        {
            throw std::invalid_argument("device.ordinal " + std::to_string(ordinal)
                + " does not match the CUDA device used by the OpenGL display; "
                  "choose the display GPU ordinal or use simple_raytracer_cli");
        }
        auto launch_options = options;
        launch_options.optix_validation = options.optix_validation || environment.validation;
        return std::make_unique<detail::SimpleRaytracerFrameSource>(
            environment.device, module_path(environment.module_directory), launch_options,
            [&task](std::string message)
            {
                task.cancellation_point();
                task.report(std::move(message));
            });
    };
    return application;
}

} // namespace renderer::simple_raytracer
