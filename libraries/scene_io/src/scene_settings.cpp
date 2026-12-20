#include <renderer/scene_io/scene_settings.hpp>
#include <renderer/config_io/json_document.hpp>
#include <renderer/config_io/json_fields.hpp>
#include <renderer/config_io/json_path.hpp>

#include <array>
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

struct InstanceCodec
{
    void read(const nlohmann::json& document, ModelInstance& value) const
    {
        config_io::JsonObjectReader fields(document);
        fields.required("id", value.id);
        fields.required("model", value.model);
        fields.field("material_overrides", value.material_overrides);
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
        std::string type = material.metallic_roughness ? "metallic_roughness" : "lambert";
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
        else if (type == "lambert")
            binder.field("reflectance", material.reflectance, config_io::JsonVector3Codec{});
        else
            throw std::invalid_argument("type: expected 'lambert' or 'metallic_roughness'");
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
        if (mr && !mr->valid())
            throw std::invalid_argument(prefix + ": metallic, roughness and roughness_y must be in [0, 1]");
        if (definition.requires_override || definition.has_non_constant_parameters()
            || definition.double_sided || !definition.textures.empty()
            || !definition.base_color_texture.empty())
            throw std::invalid_argument(prefix + ": scene overrides must be constant Lambert or metallic-roughness materials");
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