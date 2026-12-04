#pragma once

#include <renderer/app_support/device_settings.hpp>
#include <renderer/app_support/scene_json.hpp>
#include <renderer/camera/settings.hpp>
#include <renderer/simple_raytracer/visualization.hpp>
#include <renderer/image_export/export_settings.hpp>
#include <renderer/image_types/image_layout.hpp>
#include <nlohmann/json.hpp>

#include <filesystem>

namespace renderer::simple_raytracer
{
struct RendererSettings
{
    ImageExtent extent{800, 600};
    Visualization visualization = Visualization::mesh_id;
};

struct RenderConfig
{
    app_support::DeviceSettings     device;
    RendererSettings                renderer;
    camera::Settings                camera;
    image_export::ExportSettings    output{.path = "simple_raytracer.png"};
    app_support::SceneSettings      scene;
};

void from_json(const nlohmann::json& document, RendererSettings& value);
void to_json(nlohmann::json& document, const RendererSettings& value);
void from_json(const nlohmann::json& document, RenderConfig& value);
void to_json(nlohmann::json& document, const RenderConfig& value);

[[nodiscard]] RenderConfig load_render_config(const std::filesystem::path& path);
void save_render_config(const std::filesystem::path& path, const RenderConfig& config);

} // namespace renderer::simple_raytracer
