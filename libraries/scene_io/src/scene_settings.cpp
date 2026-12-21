#include <renderer/scene_io/scene_settings.hpp>
#include <renderer/config_io/json_document.hpp>
#include <renderer/config_io/json_fields.hpp>
#include <renderer/config_io/json_path.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace renderer::scene_io
{
namespace
{
using cuda_render_math::affine_transform3f;
using cuda_render_math::vec3f;
using config_io::JsonValueCodec;

void validate_name(std::string_view value, std::string_view context)
{
    if (value.empty() || value.find('\0') != std::string_view::npos)
        throw std::invalid_argument(std::string(context) + ": must be nonempty and contain no NUL");
}

void validate_path(const std::filesystem::path& path, const std::string& context)
{
    if (path.empty() || path.native().find(std::filesystem::path::value_type{})
        != std::filesystem::path::string_type::npos)
        throw std::invalid_argument(context + ": expected a nonempty path without NUL");
    if (path.has_root_name() && !path.has_root_directory())
        throw std::invalid_argument(context + ": drive-relative paths are not supported");
}

void validate_transform(const affine_transform3f& transform, const std::string& context)
{
    affine_transform3f inverse;
    if (!cuda_render_math::try_inverse(transform, inverse))
        throw std::invalid_argument(context + ": transform must have a finite float inverse");
}

void validate_color(vec3f value, bool reflectance, const std::string& context)
{
    if (!cuda_render_math::is_all_finite(value)
        || value.x < 0 || value.y < 0 || value.z < 0
        || (reflectance && (value.x > 1 || value.y > 1 || value.z > 1)))
    {
        throw std::invalid_argument(context + (reflectance
            ? ": components must be finite and in [0, 1]"
            : ": components must be finite and nonnegative"));
    }
}

struct TransformCodec
{
    void read(const nlohmann::json& document, affine_transform3f& value) const
    {
        if (!document.is_array() || document.size() != 3)
            throw std::invalid_argument("must contain three rows of four numbers");
        affine_transform3f result;
        std::array<float, 3> translation{};
        for (int row = 0; row < 3; ++row)
        {
            const auto& values = document[row];
            if (!values.is_array() || values.size() != 4)
                throw std::invalid_argument("row " + std::to_string(row) + ": expected four numbers");
            for (int col = 0; col < 3; ++col)
                JsonValueCodec{}.read(values[col], result.linear(row, col));
            JsonValueCodec{}.read(values[3], translation[row]);
        }
        result.translation = {translation[0], translation[1], translation[2]};
        value = result;
    }

    nlohmann::json write(const affine_transform3f& value) const
    {
        auto result = nlohmann::json::array();
        const std::array translation{value.translation.x, value.translation.y, value.translation.z};
        for (int row = 0; row < 3; ++row)
            result.push_back(nlohmann::json::array({value.linear(row, 0), value.linear(row, 1),
                value.linear(row, 2), translation[row]}));
        return result;
    }
};

struct ModelCodec
{
    static constexpr auto fields = [](auto& binder, auto& value)
    {
        binder.required("id", value.id);
        binder.required("path", value.path, config_io::JsonPathCodec{});
    };

    void read(const nlohmann::json& document, ModelSource& value) const
    {
        config_io::read_json_fields_in_place(document, value, fields);
    }

    nlohmann::json write(const ModelSource& value) const
    {
        return config_io::write_json_fields(value, fields);
    }
};

constexpr std::array<std::pair<std::string_view, MaterialMode>, 5> material_modes{{
    {"imported", MaterialMode::imported},
    {"opaque_base_color_lambert", MaterialMode::opaque_base_color_lambert},
    {"base_color_lambert", MaterialMode::base_color_lambert},
    {"normal_mapped_lambert", MaterialMode::normal_mapped_lambert},
    {"metallic_roughness", MaterialMode::metallic_roughness}
}};

struct AdjustmentCodec
{
    static constexpr auto fields = [](auto& binder, auto& value)
    {
        binder.optional_field("material_name", value.material_name);
        binder.optional_field("material_index", value.material_index);
        binder.optional_field("metallic", value.metallic);
        binder.optional_field("roughness", value.roughness);
        binder.optional_field("roughness_scale", value.roughness_scale);
        binder.optional_field("normal_scale", value.normal_scale);
    };

    void read(const nlohmann::json& document, MaterialAdjustment& value) const
    {
        config_io::read_json_fields_in_place(document, value, fields);
    }

    nlohmann::json write(const MaterialAdjustment& value) const
    {
        return config_io::write_json_fields(value, fields);
    }
};

struct InstanceCodec
{
    void read(const nlohmann::json& document, ModelInstance& value) const
    {
        config_io::JsonObjectReader fields(document);
        fields.required("id", value.id);
        fields.required("model", value.model);
        fields.field("material_overrides", value.material_overrides);
        fields.optional_field("material_override", value.material_override);
        fields.field("material_adjustments", value.material_adjustments, config_io::JsonArrayCodec<AdjustmentCodec>{});
        fields.field("material_mode", value.material_mode, config_io::JsonEnumCodec{material_modes});
        fields.field("flip_normal_y", value.flip_normal_y);

        vec3f translation{}, scale{1.0f};
        fields.field("translation", translation, config_io::JsonVector3Codec{});
        fields.field("scale", scale, config_io::JsonVector3Codec{});
        fields.field("transform", value.object_to_world, TransformCodec{});
        fields.finish();
        if (document.contains("transform"))
        {
            if (document.contains("translation") || document.contains("scale"))
                throw std::invalid_argument("transform: cannot be combined with translation or scale");
        }
        else
        {
            value.object_to_world = {
                {scale.x, 0, 0, 0, scale.y, 0, 0, 0, scale.z}, translation};
        }
    }

    nlohmann::json write(const ModelInstance& value) const
    {
        config_io::JsonObjectWriter fields;
        fields.required("id", value.id);
        fields.required("model", value.model);
        fields.field("transform", value.object_to_world, TransformCodec{});
        fields.optional_field("material_override", value.material_override);
        if (!value.material_adjustments.empty())
            fields.field("material_adjustments", value.material_adjustments, config_io::JsonArrayCodec<AdjustmentCodec>{});
        if (!value.material_overrides.empty())
            fields.field("material_overrides", value.material_overrides);
        if (value.material_mode != MaterialMode::imported)
            fields.field("material_mode", value.material_mode, config_io::JsonEnumCodec{material_modes});
        if (value.flip_normal_y)
            fields.field("flip_normal_y", value.flip_normal_y);
        return fields.take();
    }
};

struct MaterialCodec
{
    static constexpr auto fields = [](auto& binder, auto& value)
    {
        auto& material = value.material;
        std::string type = material.metallic_roughness ? "metallic_roughness"
            : material.mirror ? "mirror" : material.eon_roughness ? "eon" : "lambert";
        binder.required("id", value.id);
        binder.field("type", type);
        if (type == "metallic_roughness")
        {
            if constexpr (std::is_same_v<decltype(binder), config_io::JsonObjectReader&>)
                material.metallic_roughness.emplace();
            auto& mr = *material.metallic_roughness;
            binder.field("base_color", material.reflectance, config_io::JsonVector3Codec{});
            binder.field("metallic", mr.metallic);
            binder.field("roughness", mr.roughness);
            binder.optional_field("roughness_y", mr.roughness_y);
        }
        else if (type == "lambert" || type == "mirror" || type == "eon")
        {
            if constexpr (std::is_same_v<decltype(binder), config_io::JsonObjectReader&>)
            {
                material.mirror = type == "mirror";
                if (type == "eon") material.eon_roughness.emplace();
            }
            if (type == "eon") binder.required("roughness", *material.eon_roughness);
            binder.field("reflectance", material.reflectance, config_io::JsonVector3Codec{});
        }
        else
            throw std::invalid_argument("type: expected 'lambert', 'eon', 'mirror' or 'metallic_roughness'");
        binder.field("emission", material.emission, config_io::JsonVector3Codec{});
        binder.field("two_sided_emission", material.two_sided_emission);
    };

    void read(const nlohmann::json& document, NamedMaterial& value) const
    {
        config_io::read_json_fields_in_place(document, value, fields);
        value.material.name = value.id;
    }

    nlohmann::json write(const NamedMaterial& value) const
    {
        return config_io::write_json_fields(value, fields);
    }
};

constexpr auto scene_fields = [](auto& fields, auto& value)
{
    std::uint32_t version = 1;
    fields.field("schema_version", version);
    if (version != 1)
        throw std::invalid_argument("schema_version: expected 1");
    fields.field("models", value.models, config_io::JsonArrayCodec<ModelCodec>{});
    fields.field("instances", value.instances, config_io::JsonArrayCodec<InstanceCodec>{});
    fields.field("materials", value.materials, config_io::JsonArrayCodec<MaterialCodec>{});
    fields.field("allow_unimported_lights", value.allow_unimported_lights);
};
} // namespace

void validate_scene_settings(const SceneSettings& value)
{
    const bool described = !value.models.empty() || !value.instances.empty() || !value.materials.empty();
    if (described && (value.models.empty() || value.instances.empty()))
        throw std::invalid_argument("Scene needs at least one model and one instance");
    std::set<std::string, std::less<>> models, instances, materials;
    for (std::size_t i = 0; i < value.models.size(); ++i)
    {
        const auto prefix = "models[" + std::to_string(i) + "]";
        const auto& model = value.models[i];
        validate_name(model.id, prefix + ".id");
        if (!models.insert(model.id).second)
            throw std::invalid_argument(prefix + ".id: duplicate model '" + model.id + "'");
        validate_path(model.path, prefix + ".path");
    }
    for (std::size_t i = 0; i < value.materials.size(); ++i)
    {
        const auto prefix = "materials[" + std::to_string(i) + "]";
        const auto& material = value.materials[i];
        validate_name(material.id, prefix + ".id");
        if (!materials.insert(material.id).second)
            throw std::invalid_argument(prefix + ".id: duplicate material '" + material.id + "'");
        const auto& definition = material.material;
        const auto& mr = definition.metallic_roughness;
        validate_color(definition.reflectance, true, prefix + (mr ? ".base_color" : ".reflectance"));
        validate_color(definition.emission, false, prefix + ".emission");
        if (const auto* error = definition.model_error())
            throw std::invalid_argument(prefix + ": " + error);
        if (definition.requires_override || definition.has_non_constant_parameters()
            || definition.double_sided || !definition.textures.empty()
            || !definition.base_color_texture.empty())
            throw std::invalid_argument(prefix + ": scene overrides must be constant Lambert, EON, mirror or metallic-roughness materials");
    }
    for (std::size_t i = 0; i < value.instances.size(); ++i)
    {
        const auto prefix = "instances[" + std::to_string(i) + "]";
        const auto& instance = value.instances[i];
        validate_name(instance.id, prefix + ".id");
        if (!instances.insert(instance.id).second)
            throw std::invalid_argument(prefix + ".id: duplicate instance '" + instance.id + "'");
        if (!models.contains(instance.model))
            throw std::invalid_argument(prefix + ".model: unknown model '" + instance.model + "'");
        validate_transform(instance.object_to_world, prefix);
        if (instance.material_override)
        {
            if (!materials.contains(*instance.material_override))
                throw std::invalid_argument(prefix + ".material_override: unknown material '" + *instance.material_override + "'");
            if (!instance.material_overrides.empty() || !instance.material_adjustments.empty()
                || instance.material_mode != MaterialMode::imported)
                throw std::invalid_argument(prefix + ".material_override: cannot combine with other material settings");
        }
        for (std::size_t j = 0; j < instance.material_adjustments.size(); ++j)
        {
            const auto key = prefix + ".material_adjustments[" + std::to_string(j) + "]";
            const auto& a = instance.material_adjustments[j];
            if (a.material_name.has_value() == a.material_index.has_value())
                throw std::invalid_argument(key + ": specify exactly one of material_name and material_index");
            if (a.material_name) validate_name(*a.material_name, key + ".material_name");
            if (!a.metallic && !a.roughness && !a.roughness_scale && !a.normal_scale)
                throw std::invalid_argument(key + ": missing adjustment");
            if (a.roughness && a.roughness_scale)
                throw std::invalid_argument(key + ": roughness and roughness_scale are mutually exclusive");
            if (instance.material_mode != MaterialMode::metallic_roughness
                && (instance.material_mode != MaterialMode::normal_mapped_lambert
                    || a.metallic || a.roughness || a.roughness_scale))
                throw std::invalid_argument(key + ": incompatible material_mode");
            const auto unit = [](auto v) { return !v || (*v >= 0 && *v <= 1); };
            if (!unit(a.metallic) || !unit(a.roughness))
                throw std::invalid_argument(key + ": metallic and roughness must be in [0, 1]");
            if (a.roughness_scale && (!std::isfinite(*a.roughness_scale) || *a.roughness_scale < 0))
                throw std::invalid_argument(key + ": roughness_scale must be finite and nonnegative");
            if (a.normal_scale && !std::isfinite(*a.normal_scale))
                throw std::invalid_argument(key + ": normal_scale must be finite");
        }
        for (const auto& [source, target] : instance.material_overrides)
        {
            validate_name(source, prefix + ".material_overrides");
            if (!materials.contains(target))
                throw std::invalid_argument(prefix + ".material_overrides." + source
                    + ": unknown material '" + target + "'");
        }
    }
}

void from_json(const nlohmann::json& document, SceneSettings& value)
{
    SceneSettings candidate;
    std::optional<std::filesystem::path> legacy_path;
    config_io::read_json_fields_in_place(document, candidate, [&legacy_path](auto& fields, auto& target)
    {
        scene_fields(fields, target);
        fields.optional_field("model_path", legacy_path, config_io::JsonPathCodec{});
    });
    if (legacy_path)
    {
        if (document.contains("models") || document.contains("instances") || document.contains("materials"))
            throw std::invalid_argument("model_path: cannot be combined with models, instances or materials");
        validate_path(*legacy_path, "model_path");
        // 互換入力はこの境界で正規化し，以降は一種類の SceneSettings を扱う．
        candidate.models.push_back({"model", std::move(*legacy_path)});
        candidate.instances.push_back({.id = "instance", .model = "model",
            .object_to_world = {}, .material_overrides = {}});
    }
    validate_scene_settings(candidate);
    value = std::move(candidate);
}

void to_json(nlohmann::json& document, const SceneSettings& value)
{
    validate_scene_settings(value);
    if (
        value.models.empty() &&
        value.instances.empty() &&
        value.materials.empty() &&
        !value.allow_unimported_lights
    )
    {
        document = nlohmann::json::object();
    }
    else
    {
        document = config_io::write_json_fields(value, scene_fields);
    }
}

void resolve_model_paths(SceneSettings& value, const std::filesystem::path& directory)
{
    validate_scene_settings(value);
    for (auto& model : value.models)
        model.path = config_io::resolve_config_path(directory, model.path);
}

SceneSettings relative_model_paths(const SceneSettings& value, const std::filesystem::path& directory)
{
    validate_scene_settings(value);
    auto result = value;
    for (auto& model : result.models)
        model.path = config_io::relative_config_path(directory, model.path);
    return result;
}

SceneSettings load_scene_settings(const std::filesystem::path& path)
{
    const auto absolute = config_io::absolute_config_path(path);
    try
    {
        auto result = config_io::load_json_document(absolute).get<SceneSettings>();
        resolve_model_paths(result, absolute.parent_path());
        return result;
    }
    catch (const std::invalid_argument& error)
    {
        throw std::invalid_argument("Scene '" + config_io::path_to_utf8(absolute) + "': " + error.what());
    }
}

} // namespace renderer::scene_io