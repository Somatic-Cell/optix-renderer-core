#include <renderer/simple_raytracer/config.hpp>
#include <renderer/app_support/camera_json.hpp>
#include <renderer/app_support/config_file.hpp>
#include <renderer/app_support/device_json.hpp>
#include <renderer/app_support/output_json.hpp>
#include <renderer/config_io/json_fields.hpp>

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace renderer::simple_raytracer
{

namespace
{

constexpr std::array visualization_names{
    std::pair{std::string_view{"mesh_id"}, Visualization::mesh_id},
    std::pair{std::string_view{"geometric_normal"}, Visualization::geometric_normal}
};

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
    fields.field("visualization", value.visualization, config_io::JsonEnumCodec{visualization_names});
};

constexpr auto config_fields = [](auto& fields, auto& value)
{
    app_support::bind_schema_version(fields);
    fields.field("device", value.device);
    fields.field("renderer", value.renderer);
    fields.field("scene", value.scene);
    fields.field("camera", value.camera, app_support::CameraSettingsCodec{});
    fields.field("output", value.output, app_support::OutputSettingsCodec{});
};

void validate_config(const RenderConfig& value)
{
    try
    {
        image_export::validate_export_dimensions(
            value.output.format,
            value.renderer.extent.width,
            value.renderer.extent.height
        );
    }
    catch(const std::length_error& error)
    {
        throw std::invalid_argument(error.what());
    }

    // 読み込み境界でも描画時と同じ規則を使い，姿勢・投影と画像寸法を検証する．
    static_cast<void>(camera::prepare_camera(value.camera, value.renderer.extent));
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
    const auto config_path = app_support::absolute_config_path(path);
    auto config = app_support::load_config_file<RenderConfig>(config_path);
    config.output.path = app_support::resolve_config_path(
        config_path.parent_path(), config.output.path);
    if (auto& model = config.scene.model_path; model)
        model = app_support::resolve_config_path(config_path.parent_path(), *model);
    return config;
}

void save_render_config(const std::filesystem::path& path, const RenderConfig& config)
{
    const auto config_path = app_support::absolute_config_path(path);
    // 元の設定を検証してからパスを変換する
    nlohmann::json document(config);
    document["output"]["path"] = config_io::path_to_utf8(
        app_support::relative_config_path(config_path.parent_path(), config.output.path));
    if (const auto& model = config.scene.model_path; model)
        document["scene"]["model_path"] = config_io::path_to_utf8(
            app_support::relative_config_path(config_path.parent_path(), *model));
    config_io::save_json_document(config_path, document);
}


} // namespace renderer::simple_raytracer
