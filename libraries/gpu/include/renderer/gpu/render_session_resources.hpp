#pragma once

#include <renderer/gpu/submitted_image.hpp>
#include <renderer/task_execution/maintenance_status.hpp>

#include <cuda_driver_wrapper/stream.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>

namespace renderer::gpu
{

class RenderSessionResources final
{
public:
    struct Statistics
    {
        std::uint64_t parameter_uploads = 0;
        std::uint64_t frame_allocations = 0;
        std::uint64_t frame_submissions = 0;
        std::uint64_t diagnostic_clears = 0;
    };

    RenderSessionResources(
        CUdevice device, 
        ImageExtent extent, 
        std::uint32_t frame_slots,
        std::size_t parameter_bytes,
        bool diagnose_unwritten_pixels 
    );
    ~RenderSessionResources() noexcept;

    // コピー，ムーブは禁止．出力プールはこのオブジェクトのストリームを借用する
    RenderSessionResources(const RenderSessionResources&) = delete;
    RenderSessionResources operator=(const RenderSessionResources&) = delete;
    RenderSessionResources(RenderSessionResources&&) = delete;
    RenderSessionResources operator=(RenderSessionResources&&) = delete;

    [[nodiscard]] CUcontext context() const noexcept;
    [[nodiscard]] std::shared_ptr<const void> context_lifetime() const;

    [[nodiscard]] cuda_driver_wrapper::Stream& stream() noexcept;

    // 所有者は構築時に一度だけよび，初期化の GPU 処理を stream() へ投入する
    // 処理中に例外が出た場合は，デバイス側の完了を待ってから一時バッファを解放する
    void initialize(const std::function<void()>& submit);

    // 初期化が完了した最初の呼び出して retire を実行する
    // 所有者は，retire 内で初期化だけに使った一時バッファを解放する
    [[nodiscard]] task_execution::MaintenanceStatus collect(const std::function<void()>& retire);

    // prepare: 初回または invalidate_parameters() 後のスロット再利用時にのみ呼ぶ
    // 渡す領域は parameter_bytes バイト，prepare はパラメータ全体を書き込む
    // submit: 転送済みのデバイスパラメータを使い，同じ stream() に描画処理を投入する
    // セッションが投入した GPU処理の完了を待つ．バッチ描画の完了時や終了処理で使う
    [[nodiscard]] bool try_submit(
        const std::function<void(DeviceRGB32fImageView, std::span<std::byte>)>& prepare,
        const std::function<void(cuda_driver_wrapper::ConstDeviceMemoryView)>& submit
    );

    // 投入済みのパラメータを書き換えず，次に利用できるスロットへ更新を予約
    void invalidate_parameters();
    void require_usable() const;
    void wait_for_frame_slot(std::stop_token stop);
    [[nodiscard]] std::optional<gpu::SubmittedRGB32fImage> take_latest_image();

    void wait_idle();

    void drain_noexcept() noexcept;
    [[nodiscard]] Statistics statistics() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace renderer::gpu