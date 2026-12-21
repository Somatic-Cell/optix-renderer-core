#include "launch_params.hpp"
#include "reference.hpp"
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

// 材質選択と出射方向だけに依存する計算は光源ループの外で済ませる．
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
        return pl::integrate_lights(params.polygons, params.surfaces, params.lights, params.sampling,
            pixel, hit, surface, side, [&](vec3f wi, float cos_i) { return view.eval(cos_i, dot(projected, wi)); });
    }
    case scene::MaterialModel::metallic_roughness:
    {
        const auto mr = optix_scene::device::metallic_roughness(data, uv, 0.0f);
        const bsdf::MetallicRoughness material{
            {__saturatef(rgb.x), __saturatef(rgb.y), __saturatef(rgb.z)}, mr.metallic, mr.roughness};
        orthonormal_basis3f frame;
        if (mr.roughness.x == mr.roughness.y || !interaction::try_shading_frame(ns, tangent, frame))
            frame = basis_from_unit_normal(ns);
        const auto local_wo = to_local(frame, wo);
        return pl::integrate_lights(params.polygons, params.surfaces, params.lights, params.sampling,
            pixel, hit, surface, side, [&](vec3f wi, float cos_i) {
                const vec3f local_wi{dot(frame.x, wi), dot(frame.y, wi), cos_i};
                return material.eval(local_wo, local_wi, bsdf::TransportMode::radiance);
            });
    }
    case scene::MaterialModel::mirror: // CPU で拒否済み
        return {};
    }
    return {};
}

__device__ vec3f camera_value(const Ray& ray, std::uint64_t pixel)
{
    float t_max = FLT_MAX;
    const auto emission = pl::camera_emission(params.polygons, ray.origin, ray.direction, t_max);
    optixTraverse(params.traversable, cuda_interop::to_cuda(ray.origin), cuda_interop::to_cuda(ray.direction),
        0.0f, t_max, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE, 0, 1, 0);
    if (!optixHitObjectIsHit()) return emission;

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
        + reflected_radiance(surface, wo, hit, data, uv, vec3f{tangent}, pixel);
}
} // namespace

extern "C" __global__ void __raygen__reference()
{
    const uint3 index = optixGetLaunchIndex();
    const auto pixel = static_cast<std::uint64_t>(index.y) * params.width + index.x;
    const auto ray = renderer::camera::generate_ray(params.camera,
        (static_cast<float>(index.x) + 0.5f) / static_cast<float>(params.width),
        (static_cast<float>(index.y) + 0.5f) / static_cast<float>(params.height));
    const auto value = camera_value(ray, pixel);
    params.pixels[pixel] = {value.x, value.y, value.z};
}

// 背景は raygen で判定する．
extern "C" __global__ void __miss__background() {}

extern "C" __global__ void __anyhit__mask()
{
    const auto& tables = params.surfaces;
    if (!renderer::optix_scene::device::passes_alpha_mask(tables, tables.instances[optixGetInstanceId()],
        optixGetPrimitiveIndex(), optixGetTriangleBarycentrics(), 0.0f))
        optixIgnoreIntersection();
}
