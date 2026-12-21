#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/polygonal_lighting/prepare_lights.hpp>
#include <renderer/app_support/camera_json.hpp>
#include <renderer/app_support/config_file.hpp>
#include <renderer/app_support/device_json.hpp>
#include <renderer/app_support/output_json.hpp>
#include <renderer/config_io/json_fields.hpp>

#include <array>
#include <string_view>
#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::polygonal_lighting
{
namespace
{
constexpr std::array<std::pair<std::string_view, Method>, 5> methods{{
    {"reference", Method::reference}, {"ltc", Method::ltc}, {"kt2025", Method::kt2025},
    {"cltc", Method::cltc}, {"cltc_uniform", Method::cltc_uniform}
}};
constexpr std::array<std::pair<std::string_view, GgxDiffuse>, 2> diffuse_models{{
    {"gltf", GgxDiffuse::gltf}, {"lambert", GgxDiffuse::lambert}
}};

// 遮蔽の有無は設定に含めない．旧シーンの shadows などは未知のキーとして拒否する．
constexpr auto renderer_fields = [](auto& fields, auto& value)
{
    std::string type = "polygonal_lighting";
    fields.required("type", type);
    if (type != "polygonal_lighting")
        throw std::invalid_argument("type: unsupported value '" + type + "'");
    fields.field("width", value.extent.width);
    fields.field("height", value.extent.height);
    fields.field("samples_per_light", value.sampling.samples_per_light);
    fields.field("seed", value.sampling.seed);
    fields.field("method", value.method, config_io::JsonEnumCodec{methods});
    fields.field("ggx_diffuse", value.ggx_diffuse, config_io::JsonEnumCodec{diffuse_models});
    fields.field("benchmark_frames", value.benchmark_frames);
    fields.field("eon_comparison_samples", value.eon_comparison_samples);
    validate_sampling(value.sampling);
};

constexpr std::array<std::pair<std::string_view, LightShape>, 3> light_shapes{{
    {"rectangle", LightShape::rectangle},
    {"triangle", LightShape::triangle},
    {"polygon", LightShape::polygon}
}};

constexpr auto light_fields = [](auto& fields, auto& value)
{
    fields.required("id", value.id);
    fields.required("type", value.type, config_io::JsonEnumCodec{light_shapes});
    if (value.type == LightShape::rectangle)
    {
        fields.required("center", value.center, config_io::JsonVector3Codec{});
        fields.required("half_u", value.half_u, config_io::JsonVector3Codec{});
        fields.required("half_v", value.half_v, config_io::JsonVector3Codec{});
    }
    else
        fields.required("vertices", value.vertices, config_io::JsonArrayCodec<config_io::JsonVector3Codec>{});
    fields.required("radiance", value.radiance, config_io::JsonVector3Codec{});
    fields.field("two_sided", value.two_sided);
};

constexpr std::array<std::pair<std::string_view, Quadrature>, 2> quadratures{{
    {"trapezoid", Quadrature::trapezoid}, {"left", Quadrature::left}
}};

constexpr auto medium_fields = [](auto& fields, auto& value)
{
    fields.required("sigma_t", value.sigma_t, config_io::JsonVector3Codec{});
    fields.required("albedo", value.albedo, config_io::JsonVector3Codec{});
    fields.required("g", value.g);
    fields.required("miss_distance", value.miss_distance);
    fields.field("quadrature_intervals", value.quadrature_intervals);
    fields.field("quadrature", value.quadrature, config_io::JsonEnumCodec{quadratures});
    fields.field("volume_only", value.volume_only);
};

constexpr auto config_fields = [](auto& fields, auto& value)
{
    app_support::bind_schema_version(fields);
    fields.field("device", value.device);
    fields.required("renderer", value.renderer);
    fields.required("scene", value.scene);
    fields.field("lights", value.lights, config_io::JsonArrayCodec{config_io::JsonObjectCodec{light_fields}});
    fields.optional_field("medium", value.medium, config_io::JsonObjectCodec{medium_fields});
    fields.field("camera", value.camera, app_support::CameraSettingsCodec{});
    fields.field("output", value.output, app_support::OutputSettingsCodec{});
};

void validate_config(const RenderConfig& value)
{
    if (value.scene.models.empty() || value.scene.instances.empty())
        throw std::invalid_argument("scene: expected at least one model and one instance");
    try
    {
        image_export::validate_export_dimensions(
            value.output.format, value.renderer.extent.width, value.renderer.extent.height);
    }
    catch (const std::length_error& error)
    {
        throw std::invalid_argument(error.what());
    }
    validate_medium(value.medium, value.renderer.method, !value.lights.empty());
    if (value.renderer.eon_comparison_samples)
    {
        if (!is_cltc(value.renderer.method) || value.renderer.benchmark_frames || value.medium
            || value.output.format != image_export::ImageFileFormat::exr)
            throw std::invalid_argument("EON comparison requires CLTC, linear EXR, no medium and no benchmark");
        if (value.renderer.eon_comparison_samples % 2 != 0)
            throw std::invalid_argument("eon_comparison_samples must be even for the split estimate");
    }
    static_cast<void>(prepare_lights(value.lights));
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
    const auto directory = config_path.parent_path();
    config.output.path = app_support::resolve_config_path(directory, config.output.path);
    scene_io::resolve_model_paths(config.scene, directory);
    return config;
}

void save_render_config(const std::filesystem::path& path, const RenderConfig& config)
{
    const auto config_path = app_support::absolute_config_path(path);
    const auto directory = config_path.parent_path();
    nlohmann::json document(config);
    document["output"]["path"] = config_io::path_to_utf8(
        app_support::relative_config_path(directory, config.output.path));
    document["scene"] = scene_io::relative_model_paths(config.scene, directory);
    config_io::save_json_document(config_path, document);
}

} // namespace renderer::polygonal_lighting