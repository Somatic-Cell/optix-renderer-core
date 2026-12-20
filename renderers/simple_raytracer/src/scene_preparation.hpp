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
    std::optional<std::string> direct_lighting_unavailable_reason;
};

// 構造検証後，実際に配置が参照する材質だけを現在の積分器の条件で調べる．
inline std::optional<std::string> direct_lighting_unavailable_reason(const scene::Scene& source)
{
    using namespace cuda_render_math;
    if (source.unimported_light_count != 0 && !source.allow_unimported_lights)
        return "Direct lighting cannot use " + std::to_string(source.unimported_light_count)
            + " analytic light(s) that the model importer does not support";

    for (const auto& instance : source.geometry.instances)
    {
        const auto& material = source.materials[instance.material_index];
        const auto prefix = "Material '" + material.name + "': ";
        const bool mapped = material.textures.size() == 1
            && material.textures.front().semantic == scene::TextureSemantic::normal;
        if (material.requires_override || material.metallic_roughness || instance.uses_vertex_colors
            || (!mapped && (!material.textures.empty() || material.normal_scale != 1.0f)))
        {
            auto reason = material.import_diagnostic;
            if (!material.textures.empty() && reason.empty()) reason = "textures";
            if (instance.uses_vertex_colors)
                reason += (reason.empty() ? "" : ", ") + std::string("vertex colors");
            return prefix + "direct lighting requires a Lambert material or an explicit Lambert preview"
                + (reason.empty() ? "" : " (" + reason + ")");
        }
        if (!std::isfinite(material.normal_scale))
            return prefix + "normal scale must be finite";
        const auto r = material.reflectance;
        if (!is_all_finite(r) || r.x < 0 || r.y < 0 || r.z < 0 || r.x > 1 || r.y > 1 || r.z > 1)
            return prefix + "reflectance must be finite and in [0, 1]";
        const auto e = material.emission;
        if (!is_all_finite(e) || e.x < 0 || e.y < 0 || e.z < 0)
            return prefix + "emission must be finite and nonnegative";
        if (material.alpha_mode == scene::AlphaMode::mask)
        {
            if (!std::isfinite(material.alpha) || material.alpha < 0 || material.alpha > 1)
                return prefix + "alpha must be finite and in [0, 1]";
            if (!std::isfinite(material.alpha_cutoff) || material.alpha_cutoff < 0)
                return prefix + "alpha cutoff must be finite and nonnegative";
            // 光源上のサンプル点ではマスクを評価しないため，発光面には使えない．
            if (e.x > 0 || e.y > 0 || e.z > 0)
                return prefix + "direct lighting does not support alpha-masked emitters";
        }
        else if (material.alpha_mode != scene::AlphaMode::opaque)
            return prefix + "direct lighting supports only OPAQUE and MASK";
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
    result.direct_lighting_unavailable_reason = direct_lighting_unavailable_reason(source);
    if (!result.direct_lighting_unavailable_reason)
    {
        try
        {
            // 頂点の分割はライト表と GAS の構築前に済ませる．
            scene::prepare_tangents(source);
            result.lights = emitter::prepare_mesh_lights(source);
        }
        catch (const std::invalid_argument& error)
        {
            // 材質や分布の数値範囲を満たさなくても，形状の可視化は利用できる．
            result.direct_lighting_unavailable_reason = error.what();
        }
    }
    if (initial_mode == Visualization::direct_lighting && result.direct_lighting_unavailable_reason)
        throw std::invalid_argument(*result.direct_lighting_unavailable_reason);
    return result;
}
} // namespace renderer::simple_raytracer::detail
