#pragma once

#include <renderer/polygonal_lighting/sampling_settings.hpp>
#include <renderer/polygonal_lighting/light_settings.hpp>
#include <renderer/camera/settings.hpp>
#include <renderer/gpu/submitted_image.hpp>
#include <renderer/image_types/image_layout.hpp>
#include <renderer/scene/scene.hpp>
#include <renderer/task_execution/maintenance_status.hpp>
#include <cuda.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stop_token>
#include <vector>
#include <string>

namespace renderer::polygonal_lighting
{
[[nodiscard]] std::filesystem::path module_path(const std::filesystem::path& directory);

struct SessionOptions
{
    ImageExtent extent{800, 600};
    camera::Settings camera{};
    SamplingSettings sampling{};
    std::uint32_t frame_slots = 2;
    bool optix_validation = false;
    std::vector<LightSettings> lights;
};

// 1 回の投入で独立した画像を 1 枚計算する．シーンと光源表はセッション内で共有する
class RenderSession final
{
public:
    using Report = std::function<void(std::string)>;

    RenderSession(CUdevice device, const std::filesystem::path& module, scene::Scene source,
        const SessionOptions& options = {}, Report report = {});
    ~RenderSession() noexcept;
    RenderSession(const RenderSession&) = delete;
    RenderSession& operator=(const RenderSession&) = delete;

    // 明示光源を使用するセッションで，次のフレームから光源全体を置き換える
    void set_lights(std::span<const LightSettings> lights);
    void set_camera(const camera::Settings& settings);
    [[nodiscard]] camera::Settings camera_settings() const;

    [[nodiscard]] bool try_advance();
    void wait_for_frame_slot(std::stop_token stop);
    [[nodiscard]] std::optional<gpu::SubmittedRGB32fImage> take_latest_image();
    [[nodiscard]] task_execution::MaintenanceStatus collect();
    void wait_idle();

    [[nodiscard]] CUcontext context() const noexcept;
    [[nodiscard]] std::shared_ptr<const void> context_lifetime() const;
    [[nodiscard]] ImageExtent extent() const noexcept;
    [[nodiscard]] std::uint32_t frame_slot_count() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace renderer::polygonal_lighting