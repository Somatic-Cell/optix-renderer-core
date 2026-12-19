#pragma once

#include <renderer/app_support/device_settings.hpp>
#include <renderer/camera/settings.hpp>
#include <renderer/scene_io/scene_settings.hpp>
#include <renderer/scene/scene.hpp>
#include <renderer/simple_raytracer/direct_lighting_settings.hpp>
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
    DirectLightingSettings direct{};
};

struct RenderConfig
{
    app_support::DeviceSettings     device;
    RendererSettings                renderer;
    camera::Settings                camera;
    image_export::ExportSettings    output{.path = "simple_raytracer.png"};
    scene_io::SceneSettings         scene;
};

void from_json(const nlohmann::json& document, DirectLightingSettings& value);
void to_json(nlohmann::json& document, const DirectLightingSettings& value);
void from_json(const nlohmann::json& document, RendererSettings& value);
void to_json(nlohmann::json& document, const RendererSettings& value);
void from_json(const nlohmann::json& document, RenderConfig& value);
void to_json(nlohmann::json& document, const RenderConfig& value);

[[nodiscard]] RenderConfig load_render_config(const std::filesystem::path& path);
void save_render_config(const std::filesystem::path& path, const RenderConfig& config);

// シーン指定が空ならカメラ確認用の三角形，指定があれば外部モデルを構築する．
[[nodiscard]] scene::Scene build_render_scene(const scene_io::SceneSettings& settings);

} // namespace renderer::simple_raytracer
