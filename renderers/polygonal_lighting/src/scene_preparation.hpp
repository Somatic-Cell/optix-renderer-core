#pragma once

#include <renderer/emitter/sampling/mesh_light.hpp>
#include <renderer/scene/scene.hpp>
#include <renderer/scene/tangent_space.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace renderer::polygonal_lighting::detail
{
// 実験に使う配置の材質は，対応外の成分を黙って落とさずに検査する
inline void validate_material(const scene::Material& m, bool uses_vertex_colors)
{
    using scene::TextureSemantic;
    const auto error = [&](const std::string& reason)
    {
        return std::invalid_argument("Material '" + m.name + "': " + reason);
    };
    if (uses_vertex_colors) throw error("vertex colors require a material override");
    if (m.requires_override)
        throw error("material override required. " + m.import_diagnostic);
    if (const auto* reason = m.model_error()) throw error(reason);
    if (m.mirror) throw error("perfect mirrors are unsupported in polygonal_lighting");

    bool normal = false;
    for (const auto& map : m.textures)
    {
        if (map.semantic == TextureSemantic::normal && !normal)
            normal = true;
        else if (!m.metallic_roughness
            || (map.semantic != TextureSemantic::metallic && map.semantic != TextureSemantic::roughness))
            throw error("unsupported texture input");
    }
    if (!std::isfinite(m.normal_scale) || (!normal && m.normal_scale != 1.0f))
        throw error("invalid normal scale");

    const auto r = m.reflectance;
    if (!is_all_finite(r) || r.x < 0 || r.y < 0 || r.z < 0 || r.x > 1 || r.y > 1 || r.z > 1)
        throw error("reflectance must be finite and in [0, 1]");
    const auto e = m.emission;
    if (!is_all_finite(e) || e.x < 0 || e.y < 0 || e.z < 0)
        throw error("emission must be finite and nonnegative");
    if (m.alpha_mode == scene::AlphaMode::mask)
    {
        if (e.x > 0 || e.y > 0 || e.z > 0)
            throw error("alpha-masked emitters are unsupported");
        if (!(m.alpha >= 0 && m.alpha <= 1) || !std::isfinite(m.alpha_cutoff) || m.alpha_cutoff < 0)
            throw error("invalid alpha or cutoff");
    }
    else if (m.alpha_mode != scene::AlphaMode::opaque)
        throw error("only OPAQUE and MASK are supported");
}

inline std::vector<emitter::PreparedMeshLight> prepare_scene(
    scene::Scene& source, bool explicit_lights = false)
{
    scene::validate_scene(source);
    if (source.unimported_light_count != 0 && !source.allow_unimported_lights)
        throw std::invalid_argument("Scene contains unsupported analytic lights");
    for (const auto& instance : source.geometry.instances)
    {
        const auto& material = source.materials[instance.material_index];
        validate_material(material, instance.uses_vertex_colors);
        const auto e = material.emission;
        if (explicit_lights && (e.x > 0 || e.y > 0 || e.z > 0))
            throw std::invalid_argument("Cannot mix explicit lights and emitting mesh '" + material.name + "'");
    }

    // 接線生成による頂点分割を，光源表と GAS の構築に先立って完了する
    scene::prepare_tangents(source);
    if (explicit_lights) return {};
    auto lights = emitter::prepare_mesh_lights(source);
    if (lights.empty())
        throw std::invalid_argument("polygonal_lighting requires explicit lights or at least one emitting mesh");
    return lights;
}
} // namespace renderer::polygonal_lighting::detail