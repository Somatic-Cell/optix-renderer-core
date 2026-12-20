#pragma once 

#include <renderer/camera/settings.hpp>
#include <renderer/simple_raytracer/visualization.hpp>
#include <renderer/simple_raytracer/direct_lighting_settings.hpp>
#include <renderer/scene/scene.hpp>
#include <renderer/gpu/submitted_image.hpp>
#include <renderer/image_types/image_layout.hpp>
#include <renderer/task_execution/maintenance_status.hpp>

#include <cuda.h>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>

namespace renderer::simple_raytracer{


// モジュールのルートディレクトリから，セッションが読む OptiX IR のパスを組み立てる
[[nodiscard]] std::filesystem::path module_path(const std::filesystem::path& module_directory);

struct SessionOptions
{
    ImageExtent         extent{800, 600};
    camera::Settings    camera{};
    std::uint32_t       frame_slots = 2;
    bool                optix_validation = false;
    bool                diagnose_unwritten_pixels = false;
    Visualization visualization = Visualization::mesh_id;
    DirectLightingSettings direct{};
};

struct SessionStatistics
{
    std::uint64_t pipeline_builds   = 0;
    std::uint64_t gas_builds        = 0;
    std::uint64_t ias_builds        = 0;
    std::uint64_t geometry_uploads  = 0;
    std::uint64_t sbt_uploads       = 0;
    std::uint64_t parameter_uploads = 0;
    std::uint64_t frame_allocations = 0;
    std::uint64_t render_launches   = 0;
    std::uint64_t diagnostic_clears = 0;
    std::uint64_t light_table_builds = 0;
    std::uint64_t light_count = 0;
    std::uint64_t light_table_bytes = 0;
};

class RenderSession final
{
public:
    using Report = std::function<void(std::string)>;
    // ファイルの読み込み・配置・材質の解決を終えた CPU シーンを受け取る．
    RenderSession(
        CUdevice device,
        const std::filesystem::path& module,
        scene::Scene source,
        const SessionOptions& options = {},
        Report report = {}
    );

    ~RenderSession() noexcept;

    RenderSession(const RenderSession&) = delete;
    RenderSession& operator=(const RenderSession&) = delete;
    RenderSession(RenderSession&&) = delete;
    RenderSession& operator=(RenderSession&&) = delete;

    // 所有スレッドから設定を渡す．準備にはこのセッションの画像寸法を使う
    // 次の描画から適用する．投入済みの描画や取得済みの画像は変更しない
    void set_camera(const camera::Settings& camera);
    [[nodiscard]] camera::Settings camera_settings() const;


    // 次に投入するフレームから表示方式を変更する．
    void set_visualization(Visualization mode);
    [[nodiscard]] Visualization visualization() const noexcept;
    [[nodiscard]] bool materials_available() const noexcept;
    // 値がある場合は直接照明を使用できない．形状の可視化には引き続き利用できる．
    [[nodiscard]] const std::optional<std::string>& direct_lighting_unavailable_reason() const noexcept;

    // true: 1 下位の描画処理を投入した
    // false: 空きスロットがなく未投入
    [[nodiscard]] bool try_advance();

    // スロットの再利用を待つ
    // 停止リクエストが届いたら，空きを待たずに呼び出し元へ戻る
    void wait_for_frame_slot(std::stop_token stop);

    // 最新の未取得画像を 1 回だけ返す
    // 描画処理の投入や，GPU の完了待ちはしない
    // 取得前に複数回の投入が成功した場合，最後の画像だけを取得する
    // セッションを操作する同じ CPU 所有者が取得し，利用者へハンドルを渡す
    [[nodiscard]] std::optional<gpu::SubmittedRGB32fImage> take_latest_image();

    // セッションの所有者が初期化の完了をポーリングし，完了していれば一時バッファを解放する
    // 初期化が進行中のときは MaintenanceStatus::pending を返すので，後で再度呼び出すこと
    [[nodiscard]] task_execution::MaintenanceStatus collect();

    // セッションが投入した GPU処理の完了を待つ．バッチ描画の完了時や終了処理で使う
    void wait_idle();

    [[nodiscard]] CUcontext context() const noexcept;
    [[nodiscard]] std::shared_ptr<const void> context_lifetime() const;
    [[nodiscard]] ImageExtent extent() const noexcept;
    [[nodiscard]] std::uint32_t frame_slot_count() const noexcept;
    [[nodiscard]] SessionStatistics statistics() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace renderer::simple_raytracer