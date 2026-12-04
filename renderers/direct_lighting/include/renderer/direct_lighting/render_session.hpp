#pragma once

#include <renderer/direct_lighting/settings.hpp>
#include <renderer/gpu/submitted_image.hpp>
#include <renderer/image_types/image_layout.hpp>
#include <renderer/task_execution/maintenance_status.hpp>

#include <filesystem>
#include <memory>
#include <optional>
#include <stop_token>

namespace renderer::direct_lighting
{
struct SessionOptions
{
    ImageExtent extent{800, 600};
    camera::Settings camera = default_camera();
    Settings lighting;
    // 未指定時は原点を中心とする 8 × 8 の水平面を描く．
    std::optional<std::filesystem::path> model_path;
    std::uint32_t frame_slots = 2;
    bool optix_validation = false;
};

[[nodiscard]] std::filesystem::path module_path(const std::filesystem::path& module_directory);

class RenderSession final
{
public:
    RenderSession(CUdevice device, const std::filesystem::path& module, const SessionOptions& options = {});
    ~RenderSession() noexcept;
    RenderSession(const RenderSession&) = delete;
    RenderSession& operator=(const RenderSession&) = delete;

    // 入力が同じなら，各回で同じサンプルを使った独立の完成画像を返す．
    [[nodiscard]] bool try_advance();
    void wait_for_frame_slot(std::stop_token stop);
    [[nodiscard]] std::optional<gpu::SubmittedRGB32fImage> take_latest_image();
    [[nodiscard]] task_execution::MaintenanceStatus collect();
    void wait_idle();
    [[nodiscard]] CUcontext context() const noexcept;
    [[nodiscard]] ImageExtent extent() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace renderer::direct_lighting
