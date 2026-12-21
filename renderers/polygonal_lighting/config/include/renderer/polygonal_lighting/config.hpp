#pragma once

#include <renderer/app_support/device_settings.hpp>
#include <renderer/camera/settings.hpp>
#include <renderer/image_export/export_settings.hpp>
#include <renderer/image_types/image_layout.hpp>
#include <renderer/polygonal_lighting/sampling_settings.hpp>
#include <renderer/polygonal_lighting/light_settings.hpp>
#include <renderer/scene_io/scene_settings.hpp>
#include <nlohmann/json_fwd.hpp>

#include <filesystem>
#include <optional>
#include <vector>

namespace renderer::polygonal_lighting
{
struct RendererSettings
{
    ImageExtent extent{800, 600};
    SamplingSettings sampling{};
    Method method = Method::reference;
    GgxDiffuse ggx_diffuse = GgxDiffuse::gltf;
    std::uint32_t eon_comparison_samples = 0; // CLI で両近似と比較する MC の 1 灯あたりの総標本数
    std::uint32_t benchmark_frames = 0; // CLI のみ．0 は計測ループを省略
};

struct RenderConfig
{
    app_support::DeviceSettings device;
    RendererSettings renderer;
    camera::Settings camera;
    image_export::ExportSettings output{.path = "polygonal_lighting.png"};
    scene_io::SceneSettings scene;
    std::vector<LightSettings> lights;
    std::optional<MediumSettings> medium;
};

void from_json(const nlohmann::json& document, RendererSettings& value);
void to_json(nlohmann::json& document, const RendererSettings& value);
void from_json(const nlohmann::json& document, RenderConfig& value);
void to_json(nlohmann::json& document, const RenderConfig& value);

[[nodiscard]] RenderConfig load_render_config(const std::filesystem::path& path);
void save_render_config(const std::filesystem::path& path, const RenderConfig& config);

} // namespace renderer::polygonal_lighting