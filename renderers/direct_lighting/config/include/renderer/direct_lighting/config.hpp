#pragma once

#include <renderer/app_support/device_settings.hpp>
#include <renderer/app_support/scene_json.hpp>
#include <renderer/direct_lighting/settings.hpp>
#include <renderer/image_export/export_settings.hpp>
#include <renderer/image_types/image_layout.hpp>
#include <nlohmann/json_fwd.hpp>

#include <filesystem>

namespace renderer::direct_lighting
{

struct RenderConfig
{
    app_support::DeviceSettings device;
    ImageExtent extent{800, 600};
    Settings lighting;
    camera::Settings camera = default_camera();
    app_support::SceneSettings scene;
    image_export::ExportSettings output{.path = "direct_lighting.png"};
};

void from_json(const nlohmann::json& document, RenderConfig& value);
void to_json(nlohmann::json& document, const RenderConfig& value);

[[nodiscard]] RenderConfig load_render_config(const std::filesystem::path& path);

} // namespace renderer::direct_lighting
