#include "launch_params.hpp"
#include "reference.hpp"
#include "kt2025.hpp"
#include "cltc.hpp"
#include "medium_reference.hpp"
#include <renderer/bsdf/eon.hpp>
#include <renderer/bsdf/metallic_roughness.hpp>
#include <renderer/interaction/shading_frame.hpp>
#include <renderer/optix_scene/material_sampling.cuh>
#include <cuda_render_math/cuda_vector_interop.hpp>
#include <optix.h>
#include <cuda_runtime.h>

#include <cfloat>

extern "C"
{
__constant__ renderer::polygonal_lighting::LaunchParams params{};
}

namespace
{
using namespace cuda_render_math;
using namespace renderer;
namespace pl = renderer::polygonal_lighting::detail;
using renderer::polygonal_lighting::Method;

// 材質選択と出射方向だけに依存する計算は光源ループの外で済ませる．
template<Method method, bool medium>
__device__ vec3f reflected_radiance(const interaction::SurfaceInteraction& surface,
    vec3f wo, pl::TriangleId hit, const optix_scene::MaterialData& data,
    vec2f uv, vec3f tangent, std::uint64_t pixel)
{
    const auto ns = surface.shading_normal;
    const float cos_o = dot(ns, wo);
    if (cos_o == 0.0f) return {};
    const auto ng = surface.geometric_normal;
    const auto side = dot(ng, wo) >= 0.0f ? ng : -ng;
    const auto color = optix_scene::device::base_color(data, uv, 0.0f);
    const vec3f rgb{color.x, color.y, color.z};
    if constexpr (method == Method::cltc || method == Method::cltc_uniform)
    {
        const float r = data.model == scene::MaterialModel::eon ? data.roughness.x : 0.0f;
        return pl::integrate_cltc<method == Method::cltc_uniform>(
            params.polygons, surface.position, side, ns, wo, bsdf::Eon{rgb, r});
    }
    else if constexpr (method != Method::reference)
    {
        // 非対応の材質は投入前に拒否する．Lambert と EON(r=0) は単位変換だけで厳密に積分できる．
        if (data.model != scene::MaterialModel::metallic_roughness)
            return pl::integrate_ltc<false, medium>(params.polygons, surface.position, side, ns, wo,
                {rgb, {}, {}}, params.medium.sigma_t);
    }
    switch (data.model)
    {
    case scene::MaterialModel::lambert:
    case scene::MaterialModel::eon:
    {
        if (rgb.x == 0.0f && rgb.y == 0.0f && rgb.z == 0.0f) return {};
        // r = 0 は厳密に Lambert．等方性なので接線基底を作る必要がない．
        const float r = data.model == scene::MaterialModel::eon ? data.roughness.x : 0.0f;
        const auto view = bsdf::Eon{rgb, r}.prepare(cos_o);
        const auto projected = wo - ns * cos_o;
        return pl::integrate_lights<medium>(params.polygons, params.surfaces, params.lights, params.sampling,
            pixel, hit, surface, side, params.medium.sigma_t, [&](vec3f wi, float cos_i) { return view.eval(cos_i, dot(projected, wi)); });
    }
    case scene::MaterialModel::metallic_roughness:
    {
        const auto mr = optix_scene::device::metallic_roughness(data, uv, 0.0f);
        const vec3f base{__saturatef(rgb.x), __saturatef(rgb.y), __saturatef(rgb.z)};
        const auto f0 = mr.metallic * base + (1.0f - mr.metallic) * 0.04f;
        const auto diffuse = base * ((1.0f - mr.metallic) * 0.96f);
        if constexpr (method != Method::reference)
        {
            // 公開 DDS のテクセル中心．MC 側の alpha 下限を知覚的粗さに戻す．
            const float r = fmaxf(mr.roughness.x, sqrtf(bsdf::GgxDistribution::min_alpha));
            const float u = (63.0f * r + 0.5f) / 64.0f;
            const float v = (63.0f * sqrtf(1.0f - __saturatef(fabsf(cos_o))) + 0.5f) / 64.0f;
            const auto m = tex2D<float4>(params.ltc_matrix, u, v);
            const auto a = tex2D<float4>(params.ltc_amplitude, u, v);
            return pl::integrate_ltc<true, medium>(params.polygons, surface.position, side, ns, wo,
                {diffuse, f0 * a.x + (1.0f - f0) * a.y, {m.x, m.y, m.z, m.w}}, params.medium.sigma_t);
        }
        orthonormal_basis3f frame;
        if (mr.roughness.x == mr.roughness.y || !interaction::try_shading_frame(ns, tangent, frame))
            frame = basis_from_unit_normal(ns);
        const auto local_wo = to_local(frame, wo);
        if (params.ggx_diffuse == polygonal_lighting::GgxDiffuse::lambert)
        {
            const bsdf::GgxReflection glossy{bsdf::GgxDistribution::from_roughness(mr.roughness), f0};
            const bsdf::Lambert matte{diffuse};
            return pl::integrate_lights<medium>(params.polygons, params.surfaces, params.lights, params.sampling,
                pixel, hit, surface, side, params.medium.sigma_t, [&](vec3f wi, float cos_i) {
                    const vec3f local_wi{dot(frame.x, wi), dot(frame.y, wi), cos_i};
                    return matte.eval_cosines(cos_o, cos_i, bsdf::TransportMode::radiance)
                        + glossy.eval(local_wo, local_wi, bsdf::TransportMode::radiance);
                });
        }
        const bsdf::MetallicRoughness material{base, mr.metallic, mr.roughness};
        return pl::integrate_lights<medium>(params.polygons, params.surfaces, params.lights, params.sampling,
            pixel, hit, surface, side, params.medium.sigma_t, [&](vec3f wi, float cos_i) {
                const vec3f local_wi{dot(frame.x, wi), dot(frame.y, wi), cos_i};
                return material.eval(local_wo, local_wi, bsdf::TransportMode::radiance);
            });
    }
    case scene::MaterialModel::mirror: // CPU で拒否済み
        return {};
    }
    return {};
}

template<Method method, bool medium>
__device__ vec3f surface_value(const Ray& ray, std::uint64_t pixel)
{
    const pl::TriangleId hit{optixHitObjectGetInstanceId(), optixHitObjectGetPrimitiveIndex()};
    const auto bary = optixHitObjectGetTriangleBarycentrics();
    const auto& tables = params.surfaces;
    const auto& instance = tables.instances[hit.instance];
    const auto& mesh = tables.meshes[instance.mesh_index];
    const auto& data = tables.materials[instance.material_index];
    const auto* face = mesh.vertex_indices + 3ull * hit.primitive;
    const auto ng = pl::triangle_normal(instance, mesh, hit.primitive);
    auto ns = ng;
    if (const auto* normals = mesh.shading_normals)
    {
        const auto local = normals[face[0]] * (1.0f - bary.x - bary.y)
            + normals[face[1]] * bary.x + normals[face[2]] * bary.y;
        vec3f candidate{};
        if (try_normalize(transform_normal_from_inverse(instance.world_to_object, local), candidate))
            ns = candidate;
    }
    const float orientation = dot(ns, ng) < 0.0f ? -1.0f : 1.0f;
    ns *= orientation;

    vec2f uv{};
    vec4f tangent{};
    if (data.normal_texture || data.base_color_texture || data.metallic_texture || data.roughness_texture)
        uv = optix_scene::device::texture_coordinates(tables.texcoords[instance.mesh_index], face, bary);
    if (data.normal_texture || data.roughness.x != data.roughness.y)
        tangent = optix_scene::device::world_tangent(tables, instance, face, bary);
    if (data.normal_texture)
    {
        const auto local = optix_scene::device::tangent_space_normal(data, uv, 0.0f);
        ns = optix_scene::device::mapped_normal(instance, tangent, ng, ns, orientation, local);
    }

    const auto point = pl::triangle_point(instance, mesh, hit.primitive, bary.x, bary.y);
    const interaction::SurfaceInteraction surface{point, ng, ns};
    const auto wo = -ray.direction;
    return data.emission.eval(ng, wo)
        + reflected_radiance<method, medium>(surface, wo, hit, data, uv, vec3f{tangent}, pixel);
}

template<Method method, bool medium>
__device__ vec3f camera_value(const Ray& ray, std::uint64_t pixel)
{
    float t_max = FLT_MAX;
    const auto emission = pl::camera_emission(params.polygons, ray.origin, ray.direction, t_max);
    optixTraverse(params.traversable, cuda_interop::to_cuda(ray.origin), cuda_interop::to_cuda(ray.direction),
        0.0f, t_max, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE, 0, 1, 0);
    const bool hit = optixHitObjectIsHit();
    if constexpr (!medium)
    {
        return hit ? surface_value<method, false>(ray, pixel) : emission;
    }
    else
    {
        const auto& m = params.medium;
        const bool ends_on_light = !hit && t_max < FLT_MAX;
        const float extent = hit ? optixHitObjectGetRayTmax() : ends_on_light ? t_max : m.miss_distance;
        vec3f result{};
        if (!m.volume_only)
        {
            const auto boundary = hit ? surface_value<method, true>(ray, pixel) : emission;
            result = cwise_mul(pl::transmittance(m.sigma_t, extent), boundary);
        }
        if constexpr (method != Method::reference)
            result += pl::kt_airlight(params.polygons, m, params.kt, ray.origin, ray.direction, extent, ends_on_light);
        else
            result += pl::medium_reference(params.polygons, m, params.sampling, pixel, ray.origin, ray.direction, extent);
        return result;
    }
}

template<Method method, bool medium>
__device__ void render_pixel()
{
    const uint3 index = optixGetLaunchIndex();
    const auto pixel = static_cast<std::uint64_t>(index.y) * params.width + index.x;
    const auto ray = renderer::camera::generate_ray(params.camera,
        (static_cast<float>(index.x) + 0.5f) / static_cast<float>(params.width),
        (static_cast<float>(index.y) + 0.5f) / static_cast<float>(params.height));
    const auto value = camera_value<method, medium>(ray, pixel);
    RGB32f rgb{value.x, value.y, value.z};
    if constexpr (method == Method::reference)
    {
        if (params.history)
        {
            // 同一ストリーム内で各画素を 1 スレッドが所有．初回は履歴を読まない．
            if (params.frame_weight < 1.0f)
            {
                const auto prev = params.history[pixel];
                rgb.r = fmaf(params.frame_weight, rgb.r - prev.r, prev.r);
                rgb.g = fmaf(params.frame_weight, rgb.g - prev.g, prev.g);
                rgb.b = fmaf(params.frame_weight, rgb.b - prev.b, prev.b);
            }
            params.history[pixel] = rgb;
        }
    }
    params.pixels[pixel] = rgb;
}
} // namespace

extern "C" __global__ void __raygen__reference() { render_pixel<Method::reference, false>(); }
extern "C" __global__ void __raygen__ltc() { render_pixel<Method::ltc, false>(); }
extern "C" __global__ void __raygen__medium_reference() { render_pixel<Method::reference, true>(); }
extern "C" __global__ void __raygen__kt2025() { render_pixel<Method::kt2025, true>(); }
extern "C" __global__ void __raygen__cltc() { render_pixel<Method::cltc, false>(); }
extern "C" __global__ void __raygen__cltc_uniform() { render_pixel<Method::cltc_uniform, false>(); }

// 背景は raygen で判定する．
extern "C" __global__ void __miss__background() {}

extern "C" __global__ void __anyhit__mask()
{
    const auto& tables = params.surfaces;
    if (!renderer::optix_scene::device::passes_alpha_mask(tables, tables.instances[optixGetInstanceId()],
        optixGetPrimitiveIndex(), optixGetTriangleBarycentrics(), 0.0f))
        optixIgnoreIntersection();
}