#pragma once 

#include <renderer/render_viewer/application.hpp>

#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>

namespace renderer::render_viewer
{

struct ViewerOptions{
    bool visible = true;
    bool vsync = true;
    bool validation = false;
};

enum class ViewerPhase
{
    initializing,
    idle,
    submitting,
    presenting,
    failed
};

struct ViewerStatus
{
    ViewerPhase phase = ViewerPhase::initializing;
    bool render_requested = false;
    bool submission_pending = false;
    bool display_pending = false;
    bool display_dirty = false;
    bool has_image = false;
    std::string message;
    std::exception_ptr error;
};

struct ViewerStatistics
{
    std::uint64_t received_images = 0;
    std::uint64_t display_updates = 0;
};

enum class SnapshotPhase {
    idle,
    saving,
    saved,
    failed
};

struct SnapshotStatus
{
    SnapshotPhase phase = SnapshotPhase::idle;
    std::filesystem::path path;
    std::string message;
};

// ウインドウを所有するため，生成，操作，破棄は全てメインスレッドで行う
class Viewer final
{
public:
    explicit Viewer(Application application, const ViewerOptions& options = {});
    ~Viewer() noexcept;

    // copy move の禁止
    Viewer(const Viewer&)               = delete;
    Viewer& operator=(const Viewer&)    = delete;
    Viewer(Viewer &&)                   = delete;
    Viewer& operator=(Viewer&&)         = delete;

    [[nodiscard]] bool update();

    void request_render();
    // 最初のフレームを受け取った後，SourceInfo の選択肢から表示方式を選ぶ．
    void set_visualization(std::size_t index);
    
    void set_display_settings(const image_processing::OutputTransformSettings& settings);
    [[nodiscard]] image_processing::OutputTransformSettings display_settings() const;

    // 入力を検証し，次に投入できる描画へ反映する．無効な入力では現在値を変更しない．
    void set_camera_settings(const camera::Settings& settings);
    [[nodiscard]] std::optional<camera::Settings> camera_settings() const;
    // 起動時に Application::camera で指定した姿勢・投影設定を復元する．
    void reset_camera();

    [[nodiscard]] bool try_save_snapshot(std::filesystem::path path);
    [[nodiscard]] SnapshotStatus snapshot_status() const;

    void request_close();

    [[nodiscard]] ViewerStatus status() const;
    [[nodiscard]] ViewerStatistics statistics() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace renderer::render_viewer