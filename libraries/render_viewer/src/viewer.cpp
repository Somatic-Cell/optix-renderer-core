#include <renderer/render_viewer/viewer.hpp>
#include "camera_panel.hpp"
#include "snapshot_panel.hpp"
#include <renderer/image_export/snapshot_writer.hpp>
#include <renderer/cuda_gl_display/surface_presenter.hpp>
#include <renderer/image_processing/output_transform.hpp>
#include <renderer/render_execution/render_execution.hpp>
#include <renderer/viewer_ui/window.hpp>
#include <renderer/viewer_ui/workspace.hpp>
#include <cuda_driver_wrapper/event.hpp>

#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace renderer::render_viewer
{

namespace
{

namespace tasks = task_execution;
namespace cdw = cuda_driver_wrapper;

struct SharedOutputTransform
{
    // モジュールを破棄するまで，生成に使った CUDA コンテキストを保持する
    std::shared_ptr<const void> context_lifetime;
    image_processing::OutputTransform transform;

    SharedOutputTransform(const SourceInfo& info, const std::filesystem::path& path)
        : context_lifetime(info.context_lifetime), transform(info.context, path) {}
};

using Execution = render_execution::RenderExecution<FrameSource>;


struct DisplayFrame
{
    gpu::SubmittedRGB32fImage image;
    image_processing::OutputTransformSettings settings;
};

std::string failure_text(std::exception_ptr error)
{
    try 
    { 
        if(error){
            std::rethrow_exception(error);
        }  
    }
    catch (const std::exception& e) 
    { 
        return e.what(); 
    }
    catch (...) 
    { 
        return "Unknown worker failure"; 
    }

    return {};
}

viewer_ui::WindowOptions window_options(
    const Application& app,
    const ViewerOptions& options
)
{
    if (!app.create_source) throw std::invalid_argument("A frame-source factory is required");
    image_processing::validate_output_transform_settings(app.display);

    viewer_ui::WindowOptions result;
    result.title = app.title;
    result.visible = options.visible;
    result.vsync = options.vsync;
    result.check_gl_errors = options.validation;
    return result;
}
} // namespace

struct Viewer::Impl
{
    Application application_;
    viewer_ui::Window window_;
    viewer_ui::Workspace workspace_;

    // ワーカーが初期化時に一度だけ設定
    // UI は最初の画像を受け取ったあとに読む
    // 初期化中に閉じた場合も，execution_ がワーカーの終了を待ってから display_ を破棄する
    SourceInfo source_info_;
    std::shared_ptr<SharedOutputTransform> display_;
    std::unique_ptr<Execution> execution_;
    tasks::WorkerStatus worker_status_;
    std::optional<gpu::SubmittedRGB32fImage> latest_;

    std::optional<DisplayFrame> presenting_;
    std::optional<DisplayFrame> presented_;
    std::unique_ptr<cuda_gl_display::SurfacePresenter> presenter_;
    image_export::SnapshotWriter snapshot_writer_;
    SnapshotStatus snapshot_status_;
    SnapshotPanel snapshot_panel_;

    std::exception_ptr error_;
    std::string error_message_;
    bool vsync_;
    bool validation_;
    bool render_requested_ = false;
    bool display_dirty_ = false;

    image_processing::OutputTransformSettings display_settings_;
    std::optional<CameraPanel> camera_;
    // UI が最新の変更だけを保持し，ワーカーが次の要求を受け付けるときに値を渡す
    std::optional<camera::Settings> pending_camera_;
    std::optional<std::size_t> pending_visualization_;
    std::uint64_t received_images_ = 0;
    viewer_ui::WorkspacePanels panels_;

    Impl(Application application, const ViewerOptions& options)
        :   application_(std::move(application)),
            window_(window_options(application_, options)),
            vsync_(options.vsync),
            validation_(options.validation),
            display_settings_(application_.display)
    {
        panels_.draw_render_view = [this] { draw_render_view(); };
        panels_.draw_inspector = [this] { draw_inspector(); };
        panels_.draw_file_menu = [this]
        {
            const bool can_save = presented_.has_value() && !error_ && !snapshot_writer_.pending();
            if (ImGui::MenuItem("Save Snapshot...", nullptr, false, can_save))
                snapshot_panel_.request_open();
        };
    }

    void fail(std::exception_ptr error)
    {
        error_ = std::move(error);
        error_message_ = failure_text(error_);
        render_requested_ = false;
    }

    void set_display_settings(const image_processing::OutputTransformSettings& settings)
    {
        image_processing::validate_output_transform_settings(settings);
        if(settings == display_settings_) return;
        display_settings_ = settings;
        display_dirty_ = true;
    }

    void camera_changed()
    {
        pending_camera_ = camera_->settings();
        render_requested_ = true;
    }

    CameraPanel& camera_controls()
    {
        if (!camera_)
        {
            throw std::logic_error(received_images_ == 0
                ? "Camera controls are unavailable until the first renderer result"
                : "This frame source does not support camera updates");
        }
        return *camera_;
    }

    void set_camera_settings(const camera::Settings& settings)
    {
        camera_controls().set_settings(settings);
        camera_changed();
    }

    void set_visualization(std::size_t index)
    {
        if (!presenter_ || index >= source_info_.visualization_names.size())
            throw std::out_of_range("Visualization is unavailable");
        if (index == source_info_.visualization_index) return;
        source_info_.visualization_index = index;
        pending_visualization_ = index;
        render_requested_ = true;
    }

    void reset_camera()
    {
        camera_controls().reset();
        camera_changed();
    }

    void collect_result()
    {
        if (!execution_) return;
        worker_status_ = execution_->status();
        if (worker_status_.error) std::rethrow_exception(worker_status_.error);
        if (worker_status_.phase == tasks::WorkerPhase::stopped)
            throw std::runtime_error("Renderer session stopped");
        if (worker_status_.phase != tasks::WorkerPhase::completed) return;

        auto image = execution_->try_take_result();
        if (!image) return;
        latest_.emplace(std::move(*image));
        display_dirty_ = true;
        // カメラや表示方式に変更があれば，次の要求にまとめてワーカーへ渡す
        if (source_info_.progressive_visualization == source_info_.visualization_index)
            render_requested_ = true;
        if (received_images_ != (std::numeric_limits<std::uint64_t>::max)()) ++received_images_;
        worker_status_ = execution_->status();
        if (!presenter_)
        {
            if (source_info_.camera) camera_.emplace(*source_info_.camera, source_info_.extent);
            const auto view = latest_->image();
            presenter_ = std::make_unique<cuda_gl_display::SurfacePresenter>(
                view.memory.context, latest_->context_lifetime(), view.width, view.height);
        }
    }

    void update_display()
    {
        if (!presenter_) return;
        if(presenter_->poll())
        {

            presented_ = std::move(presenting_);
            presenting_.reset();
        }
        if (!latest_ || !display_dirty_ || presenter_->pending()) return;

        
        presenting_.emplace(DisplayFrame{*latest_, display_settings_});
        const bool accepted = presenter_->try_submit([this]
            (gpu::RGBA8SurfaceView surface, const cdw::Stream& stream)
        {
            const auto& frame = *presenting_;
            cdw::stream_wait_event(stream, frame.image.completion_event());
            display_->transform.enqueue(frame.image.image(), surface, stream, frame.settings);
        });
        if (accepted) display_dirty_ = false;
        else presenting_.reset(); // A refusal enqueued nothing; retry with the latest settings.
    }

    void snapshot_failed(std::exception_ptr error)
    {
        snapshot_status_.phase = SnapshotPhase::failed;
        snapshot_status_.message = "Snapshot failed: " + failure_text(error);
    }

    bool can_save_snapshot() const
    {
        return presented_.has_value() && !error_ && !snapshot_writer_.pending();
    }

    bool try_save_snapshot(std::filesystem::path path)
    {
        if (!can_save_snapshot()) return false;
        try
        {
            SnapshotStatus submitting{SnapshotPhase::saving, path, "Saving snapshot..."};
            const auto& frame = *presented_;
            // 保存が完了するまで，モジュールとそのコンテキストをまとめて保持する
            std::shared_ptr<const image_processing::OutputTransform> transform(
                display_, &display_->transform);
            if (!snapshot_writer_.try_submit(frame.image, std::move(transform), frame.settings, std::move(path)))
                return false;
            snapshot_status_ = std::move(submitting);
            return true;
        }
        catch (...)
        {
            snapshot_status_.path.clear();
            snapshot_failed(std::current_exception());
            return false;
        }
    }

    void update_snapshot()
    {
        if (!snapshot_writer_.pending()) return;
        try
        {
            if (auto path = snapshot_writer_.poll())
            {
                const auto bytes = path->u8string();
                snapshot_status_ = {SnapshotPhase::saved, std::move(*path),
                    "Saved: " + std::string(bytes.begin(), bytes.end())};
            }
        }
        catch (...) { snapshot_failed(std::current_exception()); }
    }

    void start_execution()
    {
        if (execution_) return;
        // ウィンドウを表示してから，ワーカー上でセッションと表示用モジュールを準備する
        const LaunchEnvironment environment{
            cuda_gl_display::device_for_current_gl_context(),
            application_.module_directory, validation_};
        execution_ = std::make_unique<Execution>(
            [factory = std::move(application_.create_source), environment, 
                &source_info = source_info_, &display = display_]
            (const tasks::TaskContext& task)
            {
                task.cancellation_point();
                task.report("Preparing renderer session...");
                auto source = factory(environment, task);
                if (!source) throw std::runtime_error("Frame source is null");
                task.cancellation_point();
                task.report("Loading the shared linear/surface transform module...");
                source_info = source->info();
                if (!source_info.visualization_names.empty()
                    && source_info.visualization_index >= source_info.visualization_names.size())
                    throw std::logic_error("Invalid initial visualization index");
                display = std::make_shared<SharedOutputTransform>(source_info,
                    image_processing::output_transform_module_path(environment.module_directory));
                return source;
            });
    }

    void submit_request()
    {
        if (!execution_ || !render_requested_ || !worker_status_.accepting()) return;
        const auto update = [camera = pending_camera_, mode = pending_visualization_](FrameSource& source)
        {
            if (camera) source.set_camera(*camera);
            if (mode) source.set_visualization(*mode);
        };
        if (execution_->try_request(1, update))
        {
            render_requested_ = false;
            pending_camera_.reset();
            pending_visualization_.reset();
            worker_status_ = execution_->status();
        }
    }

    ViewerStatistics statistics() const
    {
        return {received_images_, presenter_ ? presenter_->statistics().publications : 0};
    }

    ViewerStatus status() const
    {
        ViewerStatus result;
        result.render_requested = render_requested_;
        result.submission_pending =
            worker_status_.phase == tasks::WorkerPhase::queued
            || worker_status_.phase == tasks::WorkerPhase::running
            || worker_status_.phase == tasks::WorkerPhase::completed;
        result.display_dirty = display_dirty_;
        result.error = error_;

        if (error_)
        {
            result.phase = ViewerPhase::failed;
            result.message = error_message_;
            return result; // A failed presenter rejects further status queries.
        }
        result.display_pending = presenter_ && presenter_->pending();
        result.has_image = presenter_ && presenter_->has_image();
        if (!execution_ || worker_status_.phase == tasks::WorkerPhase::initializing)
        {
            result.phase = ViewerPhase::initializing;
            result.message = "Preparing renderer...";
        }
        else if (render_requested_ || result.submission_pending)
        {
            result.phase = ViewerPhase::submitting;
            result.message = "Rendering...";
        }
        else if (result.display_pending || display_dirty_)
        {
            result.phase = ViewerPhase::presenting;
            result.message = "Updating image...";
        }
        else
        {
            result.phase = ViewerPhase::idle;
            result.message = "Ready";
        }
        return result;

    }

    void draw_render_view()
    {
        if (error_) { ImGui::TextWrapped("%s", error_message_.c_str()); return; }
        if (!presenter_ || !presenter_->has_image())
        { ImGui::TextUnformatted("Preparing the first GPU image..."); return; }
        const auto available = ImGui::GetContentRegionAvail();
        if (available.x <= 0 || available.y <= 0) return;
        const float w = static_cast<float>(presenter_->width());
        const float h = static_cast<float>(presenter_->height());
        const float scale = (std::min)(available.x / w, available.y / h);
        const ImVec2 size(w * scale, h * scale);
        const auto p = ImGui::GetCursorPos();
        ImGui::SetCursorPos(ImVec2(p.x + (available.x - size.x) * 0.5f,
            p.y + (available.y - size.y) * 0.5f));
        const ImTextureRef texture(static_cast<ImTextureID>(presenter_->texture_name()));
        // レンダラと表示面の 0 行目はいずれも上端なので，UV の上下は反転しない．
        if (!camera_)
        {
            ImGui::Image(texture, size, ImVec2(0, 0), ImVec2(1, 1));
            return;
        }

        ImGui::InvisibleButton("Camera view", size,
            ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonMiddle);
        ImGui::GetWindowDrawList()->AddImage(texture, ImGui::GetItemRectMin(), ImGui::GetItemRectMax());

        const auto& io = ImGui::GetIO();
        CameraMotion motion;
        // 画像内で始まったドラッグは，ボタンを離すまで画像の外でも継続する．
        if (ImGui::IsItemActive())
        {
            const bool left = ImGui::IsMouseDragging(ImGuiMouseButton_Left);
            const bool middle = ImGui::IsMouseDragging(ImGuiMouseButton_Middle);
            if (middle || (left && io.KeyShift))
            {
                motion.pan_x = io.MouseDelta.x / size.y;
                motion.pan_y = io.MouseDelta.y / size.y;
            }
            else if (left)
            {
                motion.orbit_x = io.MouseDelta.x / size.y;
                motion.orbit_y = io.MouseDelta.y / size.y;
            }
        }
        if (ImGui::IsItemHovered() && ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY))
        {
            motion.zoom = io.MouseWheel;
        }
        if (camera_->navigate(motion)) camera_changed();
    }

    void draw_inspector()
    {
        if (camera_)
        {
            ImGui::BeginDisabled(static_cast<bool>(error_));
            if (camera_->draw()) camera_changed();
            ImGui::EndDisabled();
        }

        if (ImGui::CollapsingHeader("Image", ImGuiTreeNodeFlags_DefaultOpen))
        {
            if (presenter_)
            {
                const auto width = presenter_->width();
                const auto height = presenter_->height();
                ImGui::Text("Resolution: %u x %u", static_cast<unsigned>(width), static_cast<unsigned>(height));
            }
            else
            {
                ImGui::TextUnformatted("Preparing image...");
            }
        }

        if (ImGui::CollapsingHeader("Display", ImGuiTreeNodeFlags_DefaultOpen))
        {
            ImGui::BeginDisabled(static_cast<bool>(error_));
            if (presenter_ && !source_info_.visualization_names.empty())
            {
                const auto& names = source_info_.visualization_names;
                const auto selected = source_info_.visualization_index;
                if (ImGui::BeginCombo("Visualization", names[selected].c_str()))
                {
                    for (std::size_t i = 0; i < names.size(); ++i)
                    {
                        if (ImGui::Selectable(names[i].c_str(), i == selected)) set_visualization(i);
                        if (i == selected) ImGui::SetItemDefaultFocus();
                    }
                    ImGui::EndCombo();
                }
            }
            
            if (presenter_ && !source_info_.visualization_note.empty())
            {
                ImGui::TextWrapped("%s", source_info_.visualization_note.c_str());
            }

            float exposure = display_settings_.exposure_ev.value();
            ImGui::TextUnformatted("Exposure (EV)");
            ImGui::SetNextItemWidth(-FLT_MIN);
            bool changed = ImGui::SliderFloat("##exposure", &exposure,
                image_processing::minimum_exposure_ev, image_processing::maximum_exposure_ev,
                "%.3f", ImGuiSliderFlags_AlwaysClamp);
            
            if (ImGui::Button("Reset exposure"))
            {
                exposure = application_.display.exposure_ev.value();
                changed = true;
            }

            if (changed)
            {
                auto settings = display_settings_;
                settings.exposure_ev = image_processing::ExposureEv{exposure};
                set_display_settings(settings);
            }
            ImGui::EndDisabled();
        }

        if (error_) ImGui::TextWrapped("%s", error_message_.c_str());
        if (application_.draw_inspector) { ImGui::Separator(); application_.draw_inspector(); }
    }

    bool update()
    {
        if (window_.should_close()) return false;
        update_snapshot();
        if (!error_)
        {
            try
            {
                collect_result();
                update_display();
            }
            catch (...) { fail(std::current_exception()); }
        }

        if (!window_.begin_frame()) return !window_.should_close();
        const auto current = status();
        const bool saving = snapshot_status_.phase == SnapshotPhase::saving;
        const bool busy = saving || (current.phase != ViewerPhase::idle && current.phase != ViewerPhase::failed);
        const std::string& message = !error_ && snapshot_status_.phase != SnapshotPhase::idle
            && (saving || current.phase == ViewerPhase::idle
                || (presenter_ && source_info_.progressive_visualization == source_info_.visualization_index))
            ? snapshot_status_.message : current.message;
        if (workspace_.draw(panels_, {message, busy})) window_.request_close();
        try
        {
            if (auto path = snapshot_panel_.draw(
                    presented_.has_value() && !error_ && !snapshot_writer_.pending()))
                static_cast<void>(try_save_snapshot(std::move(*path)));
        }
        catch (...)
        {
            snapshot_status_.path.clear();
            snapshot_failed(std::current_exception());
        }
        window_.end_frame();

        if (window_.should_close()) return false;
        if(!error_)
        {
            try
            {
                start_execution();
                submit_request();
            }
            catch (...) { fail(std::current_exception()); }
        }
        if(!vsync_ && !snapshot_writer_.pending() && (error_ || status().phase == ViewerPhase::idle))
        {
            window_.wait_for_events();
        }
        return !window_.should_close();
    }
};

Viewer::Viewer(Application application, const ViewerOptions& options)
    : impl_(std::make_unique<Impl>(std::move(application), options)) {}
Viewer::~Viewer() noexcept = default;

bool Viewer::update() { return impl_->update(); }

void Viewer::request_render()
{
    impl_->window_.require_owner_thread();
    if (impl_->error_) std::rethrow_exception(impl_->error_);
    impl_->render_requested_ = true;
}

void Viewer::set_visualization(std::size_t index)
{
    impl_->window_.require_owner_thread();
    if (impl_->error_) std::rethrow_exception(impl_->error_);
    impl_->set_visualization(index);
}

void Viewer::set_display_settings(const image_processing::OutputTransformSettings& settings)
{ 
    impl_->window_.require_owner_thread();
    impl_->set_display_settings(settings); 
}

image_processing::OutputTransformSettings Viewer::display_settings() const
{
    impl_->window_.require_owner_thread();
    return impl_->display_settings_; 
}

void Viewer::set_camera_settings(const camera::Settings& settings)
{
    impl_->window_.require_owner_thread();
    if (impl_->error_) std::rethrow_exception(impl_->error_);
    impl_->set_camera_settings(settings);
}

std::optional<camera::Settings> Viewer::camera_settings() const
{
    impl_->window_.require_owner_thread();
    if (!impl_->camera_) return std::nullopt;
    return impl_->camera_->settings();
}

void Viewer::reset_camera()
{
    impl_->window_.require_owner_thread();
    if (impl_->error_) std::rethrow_exception(impl_->error_);
    impl_->reset_camera();
}

bool Viewer::try_save_snapshot(std::filesystem::path path)
{
    impl_->window_.require_owner_thread();
    return impl_->try_save_snapshot(std::move(path));
}

SnapshotStatus Viewer::snapshot_status() const
{
    impl_->window_.require_owner_thread();
    return impl_->snapshot_status_;
}

void Viewer::request_close() 
{ 
    impl_->window_.request_close(); 
}

ViewerStatus Viewer::status() const 
{ 
    impl_->window_.require_owner_thread();
    return impl_->status(); 
}

ViewerStatistics Viewer::statistics() const
{ 
    impl_->window_.require_owner_thread();
    return impl_->statistics(); 
}

} // namespace renderer::render_viewer