#pragma once

#include <renderer/camera/settings.hpp>
#include <renderer/gpu/submitted_image.hpp>
#include <renderer/image_types/image_layout.hpp>
#include <renderer/image_processing/output_transform_settings.hpp>
#include <renderer/task_execution/maintenance_status.hpp>
#include <renderer/task_execution/task_context.hpp>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <vector>

namespace renderer::render_viewer
{
struct SourceInfo
{
    CUcontext context = nullptr;
    std::shared_ptr<const void> context_lifetime;
    ImageExtent extent;
    std::optional<camera::Settings> camera;
    // 表示方式を選べるレンダラが項目名と初期選択を返す．空なら選択欄は表示しない
    std::vector<std::string> visualization_names{};
    std::size_t visualization_index = 0;
    // 利用できない表示方式など，固定シーンについて利用者へ伝える説明
    std::string visualization_note{};
    // この表示方式では，画像を受け取るたびに次の描画を要求する
    std::optional<std::size_t> progressive_visualization{};
};

// このクラスはビューワのワーカースレッドが生成，操作，破棄する
// 取得した画像ハンドルは,スレッドに渡して保持できる
// FrameSlot は 2 つ以上必要
class FrameSource
{
public:
    virtual ~FrameSource() noexcept = default;
    [[nodiscard]] virtual SourceInfo info() const = 0;

    // 対応する source は，UI で検証・準備したカメラを次の描画から使う
    // この関数もセッションを所有するワーカースレッドで呼ぶ
    virtual void set_camera(const camera::Settings&)
    {
        throw std::logic_error("This frame source does not support camera updates");
    }

    // ワーカーが info() の選択肢に対応する番号を渡す
    virtual void set_visualization(std::size_t)
    {
        throw std::logic_error("This frame source does not support visualization changes");
    }

    // 1 回の描画を投入したら true, 空きがなく再試行が必要なら false
    // GPU の完了は待たない
    [[nodiscard]] virtual bool try_advance() = 0;

    // 空きがないときにワーカーが呼ぶ．停止のリクエストが届けば待機から戻る
    virtual void wait_for_frame_slot(std::stop_token stop) = 0;

    // 最新の未取得の画像を一度だけ渡す．未取得の画像がなければ空のまま返す
    [[nodiscard]] virtual std::optional<gpu::SubmittedRGB32fImage> take_latest_image() = 0;
    virtual task_execution::MaintenanceStatus collect() = 0;
};

struct LaunchEnvironment
{
    CUdevice device = 0;
    std::filesystem::path module_directory;
    bool validation = false;
};

struct Application
{
    std::string title = "Renderer viewer";
    std::filesystem::path module_directory;
    image_processing::OutputTransformSettings display{};
    
    std::function<
        std::unique_ptr<FrameSource>(
            const LaunchEnvironment&,
            const task_execution::TaskContext&
        )
    > create_source;

    std::function<void()> draw_inspector;
};

// ウインドウが閉じるまで更新する．実行中のエラーは呼び出し側に伝える
int run(Application Application);
} // namespace renderer::render_viewer
