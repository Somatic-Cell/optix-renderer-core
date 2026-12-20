#include <renderer/scene_io/build_scene.hpp>
#include <renderer/mesh_io/load_scene.hpp>
#include <renderer/config_io/json_path.hpp>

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

// プレビュー専用．元の PBR，発光，アルファを引き継がず，基底色だけを拡散反射率に使う．
scene::Material opaque_base_color_lambert(const scene::Material& source)
{
    scene::Material result;
    result.name = source.name;
    result.reflectance = source.reflectance;
    result.source_file = source.source_file;
    for (const auto& texture : source.textures)
    {
        if (texture.semantic != scene::TextureSemantic::base_color) continue;
        const auto& file = texture.source;
        if (texture.embedded || file.empty() || file.starts_with('*') || file.starts_with("data:")
            || file.find("://") != std::string::npos)
            throw std::invalid_argument("opaque_base_color_lambert requires an external image file");
        if (!result.base_color_texture.empty() || texture.uv_set != 0 || !texture.uses_untransformed_repeat_uv)
            throw std::invalid_argument("Base color requires a single repeat texture on untransformed UV0: " + file);
        const std::filesystem::path path(std::u8string(file.begin(), file.end()));
        result.base_color_texture = (source.source_file.parent_path() / path).lexically_normal();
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
    // 同じ元材質の変換結果を全配置で共有する．元材質は通常の配置用にそのまま残す．
    std::map<std::uint32_t, std::uint32_t> lambert_materials;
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

        for (const auto& [name, replacement] : placement.material_overrides)
        {
            const auto source = model.material_names.find(name);
            if (source == model.material_names.end())
            {
                throw std::invalid_argument("Instance '" + placement.id
                    + "': material_overrides refers to unknown model material '" + name + "'");
            }
                
            if (source->second.size() != 1)
            {
                throw std::invalid_argument("Instance '" + placement.id
                    + "': model material name '" + name + "' is ambiguous");
            }

            replacements.emplace(source->second.front(), material_ids.at(replacement));
        }

        check_append(result.geometry.instances.size(), model.instances.size());
        
        for (const auto& source : model.instances)
        {
            auto instance = source;
            instance.mesh_index += model.mesh_offset;
            instance.material_index += model.material_offset;
            const auto replacement = replacements.find(source.material_index);
            if (replacement != replacements.end())
            {
                instance.material_index = replacement->second;
                instance.uses_vertex_colors = false;
            }
            else if (placement.material_mode == MaterialMode::opaque_base_color_lambert)
            {
                const auto [entry, inserted] = lambert_materials.try_emplace(instance.material_index);
                if (inserted)
                {
                    check_append(result.materials.size(), 1);
                    entry->second = index32(result.materials.size());
                    result.materials.push_back(opaque_base_color_lambert(result.materials[instance.material_index]));
                }
                instance.material_index = entry->second;
                if (!result.materials[instance.material_index].base_color_texture.empty()
                    && result.geometry.meshes[instance.mesh_index].texcoords.empty())
                    throw std::invalid_argument("Instance '" + placement.id + "/" + source.name
                        + "' has a base color texture but no UV0");
                instance.uses_vertex_colors = false;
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
    }
    return result;
}

} // namespace renderer::scene_io