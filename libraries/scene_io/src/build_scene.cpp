#include <renderer/scene_io/build_scene.hpp>
#include <renderer/mesh_io/load_scene.hpp>
#include <renderer/scene/texture_path.hpp>
#include <renderer/config_io/json_path.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

namespace renderer::scene_io
{
namespace
{

struct LoadedModel
{
    std::uint32_t mesh_offset{};
    std::uint32_t material_offset{};
    std::vector<scene::MeshInstance> instances;
    std::map<std::string, std::vector<std::uint32_t>, std::less<>> material_names;
};

std::uint32_t index32(std::size_t count)
{
    if (!std::in_range<std::uint32_t>(count))
    {
        throw std::length_error("Scene exceeds 32-bit indexing");
    }

    return static_cast<std::uint32_t>(count);
}

void check_append(std::size_t count, std::size_t additional)
{
    const auto limit = (std::numeric_limits<std::uint32_t>::max)();

    if (count > limit || additional > limit - count)
    {
        throw std::length_error("Scene exceeds 32-bit indexing");
    }
}

// 明示されたモードの入力だけを残す．Lambert 変換では PBR と発光を引き継がない．
scene::Material convert_material(const scene::Material& source, MaterialMode mode,
    const MaterialAdjustment& adjustment = {})
{
    using scene::TextureSemantic;
    scene::Material result;
    result.name = source.name;
    result.reflectance = source.reflectance;
    result.source_file = source.source_file;

    const bool mr = mode == MaterialMode::metallic_roughness;
    const bool preserve_normal = mode == MaterialMode::normal_mapped_lambert || mr;
    const bool preserve_mask = mode == MaterialMode::base_color_lambert || preserve_normal;
    if (mr)
    {
        result.metallic_roughness = source.metallic_roughness.value_or(scene::MetallicRoughness{});
        auto& params = *result.metallic_roughness;
        if (adjustment.metallic) params.metallic = *adjustment.metallic;
        if (adjustment.roughness)
        {
            params.roughness = *adjustment.roughness;
            params.roughness_y.reset();
        }
        if (adjustment.roughness_scale)
        {
            params.roughness *= *adjustment.roughness_scale;
            if (params.roughness_y) *params.roughness_y *= *adjustment.roughness_scale;
            if (!params.valid())
                throw std::invalid_argument("Material '" + source.name + "': scaled roughness outside [0, 1]");
        }
        result.emission = source.emission;
        result.two_sided_emission = source.two_sided_emission;
    }

    bool has_normal_map = false;
    for (const auto& texture : source.textures)
    {
        const auto semantic = texture.semantic;
        if (preserve_mask && semantic == TextureSemantic::opacity)
            throw std::invalid_argument("Material '" + source.name + "': separate opacity textures are unsupported");
        if (mr && semantic == TextureSemantic::emission)
            throw std::invalid_argument("Material '" + source.name + "': emission textures are unsupported");
        if (semantic == TextureSemantic::base_color)
        {
            if (!result.base_color_texture.empty())
                throw std::invalid_argument("Multiple base color textures are not supported");
            result.base_color_texture = scene::external_texture_path(source, texture);
            continue;
        }

        if (semantic == TextureSemantic::normal)
        {
            has_normal_map = true;
            const float scale = adjustment.normal_scale.value_or(source.normal_scale);
            if (!preserve_normal || scale == 0.0f) continue;
            result.normal_scale = scale;
        }
        else if (mr && (semantic == TextureSemantic::metallic || semantic == TextureSemantic::roughness))
        {
            // 同じ画像でも，定数に置き換えたチャネルだけを外す．
            if ((semantic == TextureSemantic::metallic && adjustment.metallic)
                || (semantic == TextureSemantic::roughness && adjustment.roughness))
                continue;
            // 係数が省略されたマップでは 1 を使い，明示された 0 はそのままにする．
            if (!source.metallic_roughness && semantic == TextureSemantic::metallic)
                result.metallic_roughness->metallic = 1.0f;
        }
        else
            continue;

        if (std::any_of(result.textures.begin(), result.textures.end(),
                [semantic](const auto& ref) { return ref.semantic == semantic; }))
            throw std::invalid_argument("Material '" + source.name + "': multiple textures for the same input");
        // 接線生成と GPU 転送では元の参照を使う．ここでパスと UV の条件を確認する．
        static_cast<void>(scene::external_texture_path(source, texture));
        result.textures.push_back(texture);
    }

    if (adjustment.normal_scale && !has_normal_map)
        throw std::invalid_argument("Material '" + source.name + "': normal_scale requires a normal map");

    if (preserve_mask)
    {
        if (source.alpha_mode == scene::AlphaMode::blend)
            throw std::invalid_argument("Material '" + source.name + "': BLEND is unsupported");
        result.double_sided = source.double_sided;
        if (source.alpha_mode == scene::AlphaMode::mask)
        {
            result.alpha_mode = scene::AlphaMode::mask;
            result.alpha = source.alpha;
            result.alpha_cutoff = source.alpha_cutoff;
        }
    }

    return result;
}

LoadedModel append_model(
    scene::Scene& output, 
    scene::Scene source
)
{

    check_append(output.geometry.meshes.size(), source.geometry.meshes.size());
    check_append(output.materials.size(), source.materials.size());
    
    LoadedModel loaded;
    
    loaded.mesh_offset      = index32(output.geometry.meshes.size());
    loaded.material_offset  = index32(output.materials.size());
    loaded.instances        = std::move(source.geometry.instances);
    
    for (std::size_t i = 0; i < source.materials.size(); ++i)
    {
        loaded.material_names[source.materials[i].name].push_back(index32(i));
    }

    for (auto& mesh : source.geometry.meshes)
    {
        output.geometry.meshes.push_back(std::move(mesh));
    }

    for (auto& material : source.materials)
    {
        output.materials.push_back(std::move(material));
    }

    check_append(
        output.unimported_light_count, 
        source.unimported_light_count
    );

    output.unimported_light_count += source.unimported_light_count;
    return loaded;
}
} // namespace

scene::Scene build_scene(const SceneSettings& settings)
{
    validate_scene_settings(settings);

    if (settings.models.empty() || settings.instances.empty())
    {
        throw std::invalid_argument("Scene needs at least one model and one instance");
    }

    scene::Scene result;
    result.allow_unimported_lights = settings.allow_unimported_lights;
    result.materials.clear();
    std::map<std::string, std::uint32_t, std::less<>> material_ids;

    for (const auto& definition : settings.materials)
    {
        material_ids.emplace(definition.id, index32(result.materials.size()));
        auto material = definition.material;
        material.name = definition.id;
        result.materials.push_back(std::move(material));
    }

    std::map<std::string, std::filesystem::path, std::less<>> model_paths;
    
    for (const auto& model : settings.models)
    {
        model_paths.emplace(model.id, std::filesystem::absolute(model.path).lexically_normal());
    }

    // 読み込み条件はこの段階では共通．同じ正規化パスは一度だけ読む
    std::map<std::filesystem::path, LoadedModel> loaded_models;
    // 元材質と変換モードの両方が一致する配置でのみ結果を共有する．
    std::map<std::pair<std::uint32_t, MaterialMode>, std::uint32_t> converted_materials;
    for (const auto& placement : settings.instances)
    {
        const auto& path = model_paths.at(placement.model);
        auto found = loaded_models.find(path);
        if (found == loaded_models.end())
        {
            try
            {
                auto loaded = append_model(result, mesh_io::load_scene(path));
                found = loaded_models.emplace(path, std::move(loaded)).first;
            }
            catch (const std::exception& error)
            {
                throw std::runtime_error("Model '" + placement.model + "' ("
                    + config_io::path_to_utf8(path) + "): " + error.what());
            }
        }

        const auto& model = found->second;
        std::map<std::uint32_t, std::uint32_t> replacements;

        const auto by_name = [&](const std::string& name)
        {
            const auto source = model.material_names.find(name);
            if (source == model.material_names.end())
                throw std::invalid_argument("Instance '" + placement.id + "': unknown model material '" + name + "'");
            if (source->second.size() != 1)
                throw std::invalid_argument("Instance '" + placement.id
                    + "': model material name '" + name + "' is ambiguous");
            return source->second.front();
        };
        for (const auto& [name, replacement] : placement.material_overrides)
            replacements.emplace(by_name(name), material_ids.at(replacement));

        // 番号はモデル内で解決する．同じ配置の同じ材質を参照する全メッシュで一つの結果を共有する．
        std::map<std::uint32_t, const MaterialAdjustment*> adjustments;
        for (const auto& a : placement.material_adjustments)
        {
            const auto index = a.material_index ? *a.material_index : by_name(*a.material_name);
            if (replacements.contains(index) || !adjustments.emplace(index, &a).second)
                throw std::invalid_argument("Instance '" + placement.id
                    + "': conflicting settings for material " + std::to_string(index));
        }
        const auto uniform = placement.material_override
            ? material_ids.at(*placement.material_override) : 0u;

        check_append(result.geometry.instances.size(), model.instances.size());
        
        for (const auto& source : model.instances)
        {
            auto instance = source;
            instance.flip_normal_y = placement.flip_normal_y;
            instance.mesh_index += model.mesh_offset;
            instance.material_index += model.material_offset;
            const auto replacement = replacements.find(source.material_index);
            if (placement.material_override || replacement != replacements.end())
            {
                instance.material_index = placement.material_override ? uniform : replacement->second;
                instance.uses_vertex_colors = false;
            }
            else if (placement.material_mode != MaterialMode::imported)
            {
                const auto adjustment = adjustments.find(source.material_index);
                if (adjustment != adjustments.end())
                {
                    check_append(result.materials.size(), 1);
                    const auto index = index32(result.materials.size());
                    result.materials.push_back(convert_material(result.materials[instance.material_index],
                        placement.material_mode, *adjustment->second));
                    replacements.emplace(source.material_index, index);
                    adjustments.erase(adjustment);
                    instance.material_index = index;
                }
                else
                {
                    const auto key = std::pair{instance.material_index, placement.material_mode};
                    const auto [entry, inserted] = converted_materials.try_emplace(key);
                    if (inserted)
                    {
                        check_append(result.materials.size(), 1);
                        entry->second = index32(result.materials.size());
                        result.materials.push_back(convert_material(
                            result.materials[instance.material_index], placement.material_mode));
                    }
                    instance.material_index = entry->second;
                }
                instance.uses_vertex_colors = false;
            }
            if (placement.material_mode != MaterialMode::imported)
            {
                const auto& material = result.materials[instance.material_index];
                if ((!material.base_color_texture.empty() || !material.textures.empty())
                    && result.geometry.meshes[instance.mesh_index].texcoords.empty())
                    throw std::invalid_argument("Instance '" + placement.id + "/" + source.name
                        + "' has a texture but no UV0");
            }

            instance.object_to_world = placement.object_to_world * source.object_to_world;
            instance.name = placement.id + "/" + source.name;
            
            cuda_render_math::affine_transform3f inverse;
            
            if (!cuda_render_math::try_inverse(instance.object_to_world, inverse))
            {
                throw std::invalid_argument("Instance '" + instance.name
                    + "': composed transform cannot be inverted in float precision");
            }
                
            result.geometry.instances.push_back(std::move(instance));
        }
        if (!adjustments.empty())
            throw std::invalid_argument("Instance '" + placement.id + "': unknown or unused model material "
                + std::to_string(adjustments.begin()->first));
    }
    return result;
}

} // namespace renderer::scene_io