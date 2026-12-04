#include "launch_params.hpp"
#include <renderer/optix_scene/triangle_hit.cuh>

#include <renderer/bsdf/lambert.hpp>
#include <renderer/interaction/surface_interaction.hpp>
#include <cuda_render_math/cuda_vector_interop.hpp>
#include <cuda_render_math/orthonormal_basis.hpp>
#include <cuda_sampling/random/pcg32.hpp>
#include <optix.h>

#include <cfloat>

extern "C"
{
__constant__ renderer::direct_lighting::LaunchParams params{};
}

namespace
{
using namespace cuda_render_math;
using namespace renderer;

struct TriangleId
{
    unsigned int instance;
    unsigned int primitive;
};

// direction は両端の差なので，レイパラメータ 1 が光源上のサンプルに対応する．
__device__ bool visible(vec3f origin, vec3f direction, TriangleId source, unsigned int light_instance)
{
    constexpr float before_endpoint = 0x1.fffffep-1f;
    optixTraverse(params.traversable, cuda_interop::to_cuda(origin), cuda_interop::to_cuda(direction),
        FLT_MIN, before_endpoint, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
        0, 1, 0, source.instance, source.primitive, light_instance);
    return !optixHitObjectIsHit();
}

__device__ vec3f direct_lighting_at(const interaction::SurfaceInteraction& surface, vec3f wo,
    TriangleId source, float normal_offset, std::uint64_t pixel_index)
{
    const auto frame = basis_from_unit_normal(surface.shading_normal);
    const auto wo_local = to_local(frame, wo);
    const bsdf::Lambert material{params.reflectance};
    const auto side = wo_local.z >= 0.0f ? surface.geometric_normal : -surface.geometric_normal;
    const auto origin = optix_scene::device::shadow_origin(surface.position, side, normal_offset);
    vec3d sum{};

    for (unsigned int i = 0; i < params.light_count; ++i)
    {
        const auto& light = params.lights[i];
        if (light.radiance.x == 0.0f && light.radiance.y == 0.0f && light.radiance.z == 0.0f)
            continue;
        // 光源の色や有効状態を変えても，他の光源は同じ点列で比較できる．
        cuda_sampling::pcg32 rng(params.seed, pixel_index * params.light_count + i);
        vec3f block{};
        for (unsigned int s = 0; s < params.light_samples; ++s)
        {
            // 64 個まで単精度で加算し，長い参照計算だけで生じる累積誤差を抑える．
            if (s != 0 && s % 64 == 0)
            {
                sum += vector_cast<double>(block);
                block = {};
            }
            const vec2f uv{rng.next_1d(), rng.next_1d()};
            const auto target = emitter::sample_position(light, uv);
            const auto delta = target - surface.position;
            const float r2 = dot(delta, delta);
            if (r2 == 0.0f) continue;
            const auto wi = delta * rsqrtf(r2);
            const float cos_light = dot(light.normal, -wi);
            const auto wi_local = to_local(frame, wi);
            if (cos_light <= 0.0f || wi_local.z * wo_local.z <= 0.0f) continue;
            if (params.shadows)
            {
                // 光源が誤差幅内にあると原点の移動で光源を通過し得る．その場合は元の区間を
                // 調べる．放射輝度の計算自体は常に元の位置・方向を使う．
                const auto start = dot(target - origin, side) > 0.0f ? origin : surface.position;
                if (!visible(start, target - start, source, params.first_light_instance + i)) continue;
            }

            const auto f = material.eval(wo_local, wi_local, bsdf::TransportMode::radiance);
            // 面積一様サンプルの逆密度は area．光源ごとに推定した直接照明を加える．
            const float geometry = (fabsf(wi_local.z) * cos_light) * (light.area / r2);
            block += cwise_mul(f, light.radiance) * geometry;
        }
        sum += vector_cast<double>(block);
    }
    return vector_cast<float>(sum / static_cast<double>(params.light_samples));
}

__device__ vec3f camera_radiance(const Ray& ray, std::uint64_t pixel_index)
{
    optixTraverse(params.traversable, cuda_interop::to_cuda(ray.origin), cuda_interop::to_cuda(ray.direction),
        0.0f, FLT_MAX, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
    if (!optixHitObjectIsHit()) return {};

    const TriangleId hit{optixHitObjectGetInstanceId(), optixHitObjectGetPrimitiveIndex()};
    if (hit.instance >= params.first_light_instance)
        return emitter::emitted_radiance(params.lights[hit.instance - params.first_light_instance], -ray.direction);

    unsigned int px{}, py{}, pz{}, nx{}, ny{}, nz{}, offset{};
    optixInvoke(px, py, pz, nx, ny, nz, offset);
    const vec3f normal{__uint_as_float(nx), __uint_as_float(ny), __uint_as_float(nz)};
    const interaction::SurfaceInteraction surface{
        {__uint_as_float(px), __uint_as_float(py), __uint_as_float(pz)}, normal, normal};
    return direct_lighting_at(surface, -ray.direction, hit, __uint_as_float(offset), pixel_index);
}
} // namespace

extern "C" __global__ void __raygen__camera()
{
    const uint3 index = optixGetLaunchIndex();
    const auto pixel_index = static_cast<std::uint64_t>(index.y) * params.width + index.x;
    const auto ray = renderer::camera::generate_ray(params.camera,
        (static_cast<float>(index.x) + 0.5f) / static_cast<float>(params.width),
        (static_cast<float>(index.y) + 0.5f) / static_cast<float>(params.height));
    const auto value = camera_radiance(ray, pixel_index);
    params.pixels[pixel_index] = {value.x, value.y, value.z};
}

// カメラレイとシャドウレイは raygen が hit object の miss を直接判定する．
extern "C" __global__ void __miss__background() {}

extern "C" __global__ void __closesthit__surface()
{
    const auto& mesh = *reinterpret_cast<const renderer::direct_lighting::MeshHitData*>(optixGetSbtDataPointer());
    const unsigned int primitive = optixGetPrimitiveIndex();
    const auto* index = mesh.vertex_indices + 3ull * primitive;
    const auto hit = renderer::optix_scene::device::triangle_hit(mesh.positions[index[0]],
        mesh.positions[index[1]], mesh.positions[index[2]], mesh.geometric_normals[primitive], params.shadows);
    optixSetPayload_0(__float_as_uint(hit.position.x));
    optixSetPayload_1(__float_as_uint(hit.position.y));
    optixSetPayload_2(__float_as_uint(hit.position.z));
    optixSetPayload_3(__float_as_uint(hit.normal.x));
    optixSetPayload_4(__float_as_uint(hit.normal.y));
    optixSetPayload_5(__float_as_uint(hit.normal.z));
    optixSetPayload_6(__float_as_uint(hit.normal_offset));
}

extern "C" __global__ void __anyhit__shadow()
{
    const auto instance = optixGetInstanceId();
    // 平面上の両端は互いを遮らない．この判定はレイの長さやシーンの単位に依存しない．
    if (instance == optixGetPayload_2()
        || (instance == optixGetPayload_0() && optixGetPrimitiveIndex() == optixGetPayload_1()))
        optixIgnoreIntersection();
}
