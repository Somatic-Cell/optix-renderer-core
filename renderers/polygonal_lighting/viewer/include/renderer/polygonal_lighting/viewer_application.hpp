#pragma once

#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/polygonal_lighting/render_session.hpp>
#include <renderer/render_viewer/application.hpp>
#include <renderer/render_viewer/session_frame_source.hpp>
#include <renderer/scene_io/build_scene.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <imgui.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::polygonal_lighting
{
namespace detail
{
// UI が参照するのはワーカーで取得した数値のみ．CUDA イベントはワーカーが回収する．
struct LightingStats
{
    std::mutex mutex;
    Method method = Method::reference;
    std::uint64_t submitted = 0;
    std::optional<float> gpu_ms;
};

class LightingFrameSource final : public render_viewer::SessionFrameSource<RenderSession>
{
public:
    template<class... Args>
    LightingFrameSource(std::shared_ptr<LightingStats> stats, Args&&... args)
        : SessionFrameSource(std::forward<Args>(args)...), stats_(std::move(stats)) {}

    [[nodiscard]] render_viewer::SourceInfo info() const override
    {
        auto result = SessionFrameSource::info();
        result.visualization_names = {"Monte Carlo"};
        result.progressive_visualization = 0;
        const std::string name = method_name(session_.analytic_method());
        if (const auto& reason = session_.analytic_unavailable_reason())
            result.visualization_note = name + " unavailable: " + *reason;
        else
        {
            result.visualization_names.push_back(name);
            if (session_.analytic_method() == Method::cltc)
                result.visualization_names.emplace_back(method_name(Method::cltc_uniform));
        }
        result.visualization_index = session_.method() == Method::reference ? 0 :
            session_.method() == Method::cltc_uniform ? 2 : 1;
        return result;
    }

    void set_visualization(std::size_t index) override
    {
        session_.set_method(index == 0 ? Method::reference :
            index == 2 ? Method::cltc_uniform : session_.analytic_method());
    }

    task_execution::MaintenanceStatus collect() override
    {
        const auto status = session_.collect();
        const std::lock_guard lock(stats_->mutex);
        stats_->method = session_.method();
        stats_->submitted = session_.accumulated_samples_per_light();
        stats_->gpu_ms = session_.last_gpu_ms();
        return status;
    }

private:
    std::shared_ptr<LightingStats> stats_;
};
} // namespace detail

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
    options.method = config.renderer.method;
    options.ggx_diffuse = config.renderer.ggx_diffuse;
    options.progressive = true;
    options.timing = true;
    options.lights = config.lights;
    options.medium = config.medium;
    options.frame_slots = 2;
    options.optix_validation = config.device.optix_validation;

    const auto stats = std::make_shared<detail::LightingStats>();
    stats->method = options.method;
    application.draw_inspector = [stats, medium = config.medium]
    {
        const std::lock_guard lock(stats->mutex);
        if (medium)
        {
            ImGui::Text("HG g = %.3f (%s)", medium->g, medium->volume_only ? "volume only" : "surface + volume");
            if (stats->method == Method::kt2025)
                ImGui::Text("KT 2025: %u intervals (%s)", medium->quadrature_intervals,
                    medium->quadrature == Quadrature::trapezoid ? "trapezoid" : "left");
        }
        if (stats->method == Method::reference)
            ImGui::Text("MC samples / light (submitted): %llu", static_cast<unsigned long long>(stats->submitted));
        if (stats->gpu_ms)
        {
            const auto label = method_name(stats->method);
            ImGui::Text("Last GPU pass (%s): %.3f ms", label, *stats->gpu_ms);
        }
    };

    application.create_source = [options, stats, scene_settings = config.scene, ordinal = config.device.ordinal](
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
        return std::make_unique<detail::LightingFrameSource>(
            stats, environment.device, module_path(environment.module_directory),
            std::move(scene), launch_options, report);
    };
    return application;
}

} // namespace renderer::polygonal_lighting