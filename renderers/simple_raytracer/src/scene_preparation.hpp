#pragma once

#include <renderer/emitter/sampling/mesh_light.hpp>
#include <renderer/scene/scene.hpp>
#include <renderer/scene/tangent_space.hpp>
#include <renderer/simple_raytracer/visualization.hpp>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace renderer::simple_raytracer::detail
{
struct ScenePreparation
{
    std::vector<emitter::PreparedMeshLight> lights;
    bool materials_available = false;
    std::optional<std::string> direct_lighting_unavailable_reason;
};

// 構造検証後，実際に配置が参照する材質だけを調べる．診断文は判定に使わない
inline std::optional<std::string> material_unavailable_reason(const scene::Scene& source)
{
    using namespace cuda_render_math;
    using scene::TextureSemantic;
    for (const auto& instance : source.geometry.instances)
    {
        const auto& material = source.materials[instance.material_index];
        const auto prefix = [&] { return "Material '" + material.name + "': "; };
        if (material.requires_override || instance.uses_vertex_colors)
        {
            auto reason = material.import_diagnostic;
            if (instance.uses_vertex_colors)
                reason += (reason.empty() ? "" : ", ") + std::string("vertex colors");
            return prefix() + "choose a supported material mode or override"
                + (reason.empty() ? "" : " (" + reason + ")");
        }
        const auto& mr = material.metallic_roughness;
        if (mr && !mr->valid())
            return prefix() + "metallic and roughness must be in [0, 1]";
        bool normal = false;
        for (const auto& map : material.textures)
        {
            if (map.semantic == TextureSemantic::normal && !normal)
                normal = true;
            else if (!mr || (map.semantic != TextureSemantic::metallic && map.semantic != TextureSemantic::roughness))
                return prefix() + "unsupported texture input";
        }
        if (!std::isfinite(material.normal_scale) || (!normal && material.normal_scale != 1.0f))
            return prefix() + "invalid normal scale";
        const auto r = material.reflectance;
        if (!is_all_finite(r) || r.x < 0 || r.y < 0 || r.z < 0 || r.x > 1 || r.y > 1 || r.z > 1)
            return prefix() + "reflectance must be finite and in [0, 1]";
        const auto e = material.emission;
        if (!is_all_finite(e) || e.x < 0 || e.y < 0 || e.z < 0)
            return prefix() + "emission must be finite and nonnegative";
        if (material.alpha_mode == scene::AlphaMode::mask)
        {
            if (!std::isfinite(material.alpha) || material.alpha < 0 || material.alpha > 1)
                return prefix() + "alpha must be finite and in [0, 1]";
            if (!std::isfinite(material.alpha_cutoff) || material.alpha_cutoff < 0)
                return prefix() + "alpha cutoff must be finite and nonnegative";
        }
        else if (material.alpha_mode != scene::AlphaMode::opaque)
            return prefix() + "only OPAQUE and MASK are supported";
    }
    return std::nullopt;
}

// 材質表示に光源は不要．未対応の反射モデルを Lambert として描画しない
inline std::optional<std::string> direct_lighting_unavailable_reason(const scene::Scene& source)
{
    if (source.unimported_light_count != 0 && !source.allow_unimported_lights)
        return "Direct lighting cannot use " + std::to_string(source.unimported_light_count)
            + " analytic light(s) that the model importer does not support";
    for (const auto& instance : source.geometry.instances)
    {
        const auto& m = source.materials[instance.material_index];
        if (m.metallic_roughness)
            return "Material '" + m.name + "': metallic-roughness shading is not yet available";
        // 光源上のサンプル点ではマスクを評価しない．
        if (m.alpha_mode == scene::AlphaMode::mask
            && (m.emission.x > 0 || m.emission.y > 0 || m.emission.z > 0))
            return "Material '" + m.name + "': direct lighting does not support alpha-masked emitters";
    }
    return std::nullopt;
}

// セッションの CPU 入力境界．以降は不変の Scene と準備済みの表を使う．
// ライト表の CPU 準備をここで済ませ，元の頂点・属性配列は GPU 転送用の
// staging へコピーした後に解放する．GPU のライト表は初回使用時に作る．
inline ScenePreparation prepare_scene(scene::Scene& source, Visualization initial_mode)
{
    scene::validate_scene(source);
    if (source.geometry.instances.empty())
        throw std::invalid_argument("Render scene must contain at least one instance");

    ScenePreparation result;
    result.direct_lighting_unavailable_reason = material_unavailable_reason(source);
    if (!result.direct_lighting_unavailable_reason)
    {
        try
        {
            // 頂点の分割はライト表と GAS の構築前に済ませる．
            scene::prepare_tangents(source);
            result.materials_available = true;
            result.direct_lighting_unavailable_reason = direct_lighting_unavailable_reason(source);
            if (!result.direct_lighting_unavailable_reason)
                result.lights = emitter::prepare_mesh_lights(source);
        }
        catch (const std::invalid_argument& error)
        {
            // 材質や分布の数値範囲を満たさなくても，形状の可視化は利用できる．
            result.direct_lighting_unavailable_reason = error.what();
        }
    }
    if ((initial_mode == Visualization::direct_lighting
        || (initial_mode == Visualization::metallic_roughness && !result.materials_available))
        && result.direct_lighting_unavailable_reason)
        throw std::invalid_argument(*result.direct_lighting_unavailable_reason);
    return result;
}
} // namespace renderer::simple_raytracer::detail