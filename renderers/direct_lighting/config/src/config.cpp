#include <renderer/direct_lighting/config.hpp>
#include <renderer/app_support/camera_json.hpp>
#include <renderer/app_support/config_file.hpp>
#include <renderer/app_support/device_json.hpp>
#include <renderer/app_support/output_json.hpp>
#include <renderer/app_support/rectangle_lights_json.hpp>
#include <renderer/config_io/json_fields.hpp>

#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::direct_lighting
{
namespace
{

constexpr auto renderer_fields = [](auto& fields, auto& config)
{
    std::string type = "direct_lighting";
    fields.field("type", type);
    if (type != "direct_lighting")
        throw std::invalid_argument("type: unsupported renderer '" + type + "'");
    fields.field("width", config.extent.width);
    fields.field("height", config.extent.height);
    fields.field("seed", config.lighting.seed);
    fields.field("light_samples", config.lighting.light_samples);
    fields.field("visibility", config.lighting.visibility);
};

constexpr auto material_fields = [](auto& fields, auto& reflectance)
{
    std::string type = "lambert";
    fields.field("type", type);
    if (type != "lambert")
        throw std::invalid_argument("type: unsupported material '" + type + "'");
    fields.field("reflectance", reflectance, config_io::JsonVector3Codec{});
};

constexpr auto config_fields = [](auto& fields, auto& config)
{
    app_support::bind_schema_version(fields);
    fields.field("device", config.device);
    fields.field("renderer", config, config_io::JsonObjectCodec{renderer_fields});
    fields.field("scene", config.scene);
    fields.field("camera", config.camera, app_support::CameraSettingsCodec{});
    fields.field("material", config.lighting.reflectance, config_io::JsonObjectCodec{material_fields});
    fields.field("lights", config.lighting.lights, app_support::RectangleLightsCodec{});
    fields.field("output", config.output, app_support::OutputSettingsCodec{});
};

void validate_config(const RenderConfig& config)
{
    try
    {
        image_export::validate_export_dimensions(config.output.format, config.extent.width, config.extent.height);
    }
    catch (const std::length_error& error)
    {
        throw std::invalid_argument(error.what());
    }
    static_cast<void>(camera::prepare_camera(config.camera, config.extent));
    validate_settings(config.lighting);
}

} // namespace

void from_json(const nlohmann::json& document, RenderConfig& value)
{
    RenderConfig candidate;
    config_io::read_json_fields_in_place(document, candidate, config_fields);
    validate_config(candidate);
    value = std::move(candidate);
}

void to_json(nlohmann::json& document, const RenderConfig& value)
{
    validate_config(value);
    document = config_io::write_json_fields(value, config_fields);
}

RenderConfig load_render_config(const std::filesystem::path& path)
{
    const auto absolute = app_support::absolute_config_path(path);
    auto config = app_support::load_config_file<RenderConfig>(absolute);
    config.output.path = app_support::resolve_config_path(absolute.parent_path(), config.output.path);
    if (auto& model = config.scene.model_path; model)
        model = app_support::resolve_config_path(absolute.parent_path(), *model);
    return config;
}

} // namespace renderer::direct_lighting
