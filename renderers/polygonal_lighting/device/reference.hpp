#pragma once

#include "polygon.hpp"
#include "transmittance.hpp"
#include <renderer/interaction/surface_interaction.hpp>
#include <renderer/optix_scene/mesh_light_tables_view.hpp>
#include <renderer/optix_scene/surface_tables_view.hpp>
#include <renderer/polygonal_lighting/sampling_settings.hpp>
#include <renderer/sampling/geometry.hpp>
#include <cuda_sampling/random/pcg32.hpp>

#include <cfloat>
#include <cstdint>

namespace renderer::polygonal_lighting::detail
{
using cuda_render_math::vec3f;

struct TriangleId
{
    unsigned int instance;
    unsigned int primitive;
};

// カメラの交点と光源上の標本で，同じ重心座標の規約を使う．
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f triangle_point(
    const optix_scene::InstanceData& instance, const optix_scene::TriangleMeshView& mesh,
    unsigned int primitive, float b1, float b2)
{
    const auto* face = mesh.vertex_indices + 3ull * primitive;
    const auto p0 = mesh.positions[face[0]];
    const auto e1 = mesh.positions[face[1]] - p0;
    const auto e2 = mesh.positions[face[2]] - p0;
    return transform_point(instance.object_to_world, p0 + (e1 * b1 + e2 * b2));
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f triangle_normal(
    const optix_scene::InstanceData& instance, const optix_scene::TriangleMeshView& mesh,
    unsigned int primitive)
{
    const auto n = transform_normal_from_inverse(instance.world_to_object, mesh.geometric_normals[primitive]);
    const float n2 = dot(n, n);
    return n2 >= FLT_MIN && n2 <= FLT_MAX ? n * cuda_render_math::rsqrt(n2) : normalize_robust(n);
}

// 平面光源では dω = |h| / r³ dA．光源から受光点までの符号付き高さ h は
// 同じ光源上の全標本で共通なので，発光面の表裏判定もここで済む．
template<bool medium, class Eval>
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f integrate_polygons(
    const PolygonLights& polygons, const SamplingSettings& settings, std::uint64_t pixel,
    const interaction::SurfaceInteraction& surface, vec3f side, vec3f sigma_t, Eval eval)
{
    cuda_sampling::pcg32 rng(settings.seed, pixel);
    const float inv_count = 1.0f / static_cast<float>(settings.samples_per_light);
    vec3f result{};
    for (unsigned int i = 0; i < polygons.count; ++i)
    {
        const auto& light = polygons.lights[i];
        const auto* v = polygons.vertices + light.first;
        const float h = dot(light.normal, surface.position - v[0].position);
        if (h == 0.0f || (h < 0.0f && !light.emission.two_sided)) continue;
        vec3f sum{};
        for (unsigned int s = 0; s < settings.samples_per_light; ++s)
        {
            const auto sample = sample_polygon(light, v, {rng.next_1d(), rng.next_1d()});
            const auto delta = sample.point - surface.position;
            if (dot(side, delta) <= 0.0f) continue;
            const float r2 = dot(delta, delta);
            if (!(r2 > 0.0f)) continue;
            const float inv_r = cuda_render_math::rsqrt(r2);
            const auto wi = delta * inv_r;
            const float cos_i = dot(surface.shading_normal, wi);
            const float cos_light = cuda_render_math::abs(h) * inv_r;
            const float weight = (sample.inverse_pdf * inv_r) * inv_r;
            auto f = eval(wi, cos_i);
            if constexpr (medium) f = cwise_mul(f, transmittance(sigma_t, ::sqrtf(r2)));
            sum += f * (cuda_render_math::abs(cos_i) * cos_light * weight);
        }
        result += cwise_mul(light.emission.radiance, sum * inv_count);
    }
    return result;
}

// 全光源を列挙し，光源ごとの面積積分の推定値を足す．
// eval は余弦を含まない BRDF．pdf_area は光源内で三角形を選ぶ確率を含む．
template<bool medium, class Eval>
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f integrate_lights(
    const PolygonLights& polygons, const optix_scene::SurfaceTablesView& tables,
    const optix_scene::MeshLightTablesView& lights,
    const SamplingSettings& settings, std::uint64_t pixel, TriangleId hit,
    const interaction::SurfaceInteraction& surface, vec3f side, vec3f sigma_t, Eval eval)
{
    if (medium || polygons.count)
        return integrate_polygons<medium>(polygons, settings, pixel, surface, side, sigma_t, eval);

    // D1 の発光メッシュを持つシーン専用．
    cuda_sampling::pcg32 rng(settings.seed, pixel);
    const float inv_count = 1.0f / static_cast<float>(settings.samples_per_light);
    vec3f result{};
    for (unsigned int i = 0; i < lights.count; ++i)
    {
        const auto& light = lights.lights[i];
        const auto& instance = tables.instances[light.instance_index];
        const auto& mesh = tables.meshes[instance.mesh_index];
        const auto emission = tables.materials[instance.material_index].emission;
        vec3f sum{};
        for (unsigned int s = 0; s < settings.samples_per_light; ++s)
        {
            unsigned int primitive = 0;
            if (light.triangle_count > 1)
            {
                const auto column = emitter::uniform_index(rng, light.triangle_count);
                primitive = emitter::sample_alias(light.triangles, column, rng.next_uint32());
            }
            const auto b = sampling::sample_uniform_triangle({rng.next_1d(), rng.next_1d()});
            // 自分自身の三角形は立体角がゼロ．再抽選すると他の面の寄与が増えてしまう．
            if (light.instance_index == hit.instance && primitive == hit.primitive) continue;
            const auto delta = triangle_point(instance, mesh, primitive, b.y, b.z) - surface.position;
            const float r2 = dot(delta, delta);
            if (!(r2 > 0.0f)) continue;
            const auto wi = delta * cuda_render_math::rsqrt(r2);
            if (dot(side, wi) <= 0.0f) continue;

            const float cos_light = dot(triangle_normal(instance, mesh, primitive), -wi);
            if (!emission.two_sided && cos_light <= 0.0f) continue;
            const float cos_i = dot(surface.shading_normal, wi);
            const float geometry = cuda_render_math::abs(cos_i) * cuda_render_math::abs(cos_light);
            sum += eval(wi, cos_i) * ((geometry / optix_scene::pdf_area(light, primitive)) / r2);
        }
        result += cwise_mul(emission.radiance, sum * inv_count);
    }
    return result;
}
} // namespace renderer::polygonal_lighting::detail