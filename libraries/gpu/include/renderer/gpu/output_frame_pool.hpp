#pragma once 

#include <renderer/gpu/submitted_image.hpp>
#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stop_token>

namespace renderer::gpu
{

// レンダラが表示，保存時に渡す RGB32f 形式の出力画像を所有
// プールの操作は所有者が直列に行う
// 画像ハンドルは別のスレッドに渡すことができる
class OutputFramePool final
{
public:
    // stream は借用する．プールの破棄が終わるまで同じストリームを維持する
    OutputFramePool(
        std::shared_ptr<cuda_driver_wrapper::RetainPrimaryContext> context,
        cuda_driver_wrapper::Stream& stream, 
        ImageExtent extent,
        std::uint32_t slot_count
    );
    ~OutputFramePool() noexcept;
    
    OutputFramePool(const OutputFramePool&) = delete;
    OutputFramePool& operator=(const OutputFramePool&) = delete;
    OutputFramePool(OutputFramePool&&) = delete;
    OutputFramePool& operator=(OutputFramePool&&) = delete;

    [[nodiscard]] CUdeviceptr pixel_address(std::size_t slot) const;

    [[nodiscard]] bool try_submit(const std::function<void(std::size_t, DeviceRGB32fImageView)>& write);
    void wait_for_slot(std::stop_token stop);

    void check_error() const;

    [[nodiscard]] std::optional<SubmittedRGB32fImage> take_latest_image();

    void wait_idle();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace renderer::gpu