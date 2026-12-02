#include <renderer/simple_raytracer/config.hpp>
#include <renderer/app_support/camera_json.hpp>
#include <renderer/app_support/config_json.hpp>
#include <renderer/config_io/json_fields.hpp>

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace renderer::simple_raytracer
{

namespace
{

constexpr auto renderer_fields = [](auto& fields, auto& value)
{
    constexpr std::string_view renderer_name = "simple_raytracer";
    std::string type(renderer_name);
    fields.field("type", type);
    if(type != renderer_name)
    {
        throw std::invalid_argument("type: unsupported value '" + type + "'");
    }
    fields.field("width",   value.extent.width);
    fields.field("height",  value.extent.height);
};

constexpr auto config_fields = [](auto& fields, auto& value)
{
    app_support::bind_schema_version(fields);
    fields.field("device", value.device);
    fields.field("renderer", value.renderer);
    fields.field("camera", value.camera, app_support::CameraSettingsCodec{});
    fields.field("output", value.output, app_support::OutputSettingsCodec{});
};

void validate_outout_dimensions(const RenderConfig& value)
{
    try
    {
        image_export::validate_export_dimensions(
            value.output.format,
            value.renderer.extent.width,
            value.renderer.extent.height
        );
    }
    catch(const std::exception& error)
    {
        throw std::invalid_argument(error.what());
    }
}

} // namespace

void from_json(const nlohmann::json& document, RendererSettings& value)
{
    config_io::read_json_fields(document, value, renderer_fields);
}

void to_json(nlohmann::json& document, const RendererSettings& value)
{
    document = config_io::write_json_fields(value, renderer_fields);
}


void from_json(const nlohmann::json& document, RendererConfig& value)
{
    RenderConfig candidate;
    config_io::read_json_fields_in_place(document, candidate, config_fields);
    validate_outout_dimensions(candidate);
    value = std::move(candidate);
}

void to_json(nlohmann::json& document, const RendererConfig& value)
{
    validate_outout_dimensions(value);
    document = config_io::write_json_fields(value, config_fields);
}

RenderConfig load_render_config(const std::filesystem::path& path)
{
    return app_support::load_config_file<RenderConfig>(path);
}
void save_render_config(cosnt std::filesystem::path& path, const RenderConfig& config)
{
    app_support::save_config_file(path, config);
}


} // namespace renderer::simple_raytracer
