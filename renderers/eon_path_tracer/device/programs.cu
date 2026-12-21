#include "launch_params.hpp"
#include <renderer/optix_scene/triangle_hit.cuh>
#include <cuda_render_math/cuda_vector_interop.hpp>
#include <cuda_render_math/orthonormal_basis.hpp>
#include <cuda_sampling/random/pcg32.hpp>
#include <optix.h>
#include <cuda_runtime.h>
#include <cfloat>

extern "C"
{
__constant__ renderer::eon_path_tracer::LaunchParams params{};
}

namespace
{
using namespace renderer;
using namespace renderer::eon_path_tracer;
using namespace cuda_render_math;
using cuda_sampling::pcg32;

struct Vertex
{
    vec3f point, origin, ng;
    orthonormal_basis3f frame;
    Proposal proposal;
};

__device__ Vertex vertex(vec3f wo)
{
    const auto instance = params.surfaces.instances[optixHitObjectGetInstanceId()];
    const auto& material = params.surfaces.materials[instance.material_index];
    unsigned px{}, py{}, pz{}, gx{}, gy{}, gz{}, nx{}, ny{}, nz{}, offset{};
    optixInvoke(px, py, pz, gx, gy, gz, nx, ny, nz, offset);
    const vec3f p{__uint_as_float(px), __uint_as_float(py), __uint_as_float(pz)};
    vec3f ng{__uint_as_float(gx), __uint_as_float(gy), __uint_as_float(gz)};
    vec3f ns{__uint_as_float(nx), __uint_as_float(ny), __uint_as_float(nz)};
    if (dot(ng, wo) < 0.0f) ng = -ng;
    if (dot(ns, ng) < 0.0f) ns = -ns;
    if (dot(ns, wo) <= 0.0f) ns = ng;
    const auto frame = basis_from_unit_normal(ns);
    const auto origin = optix_scene::device::shadow_origin(p, ng, __uint_as_float(offset));
    return {p, origin, ng, frame, {params.sampler, {material.reflectance, material.roughness.x},
        to_local(frame, wo)}};
}

// 発光矩形は GAS に含めない．可視性はオフセット後の原点から目標点まで判定する．
__device__ bool blocked(vec3f origin, vec3f target)
{
    optixTraverse(params.traversable, cuda_interop::to_cuda(origin),
        cuda_interop::to_cuda(target - origin), 0.0f, 1.0f, 0.0f, OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT | OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
    return optixHitObjectIsHit();
}

__device__ vec3f next_event(const Vertex& v, vec2f u)
{
    const auto& light = params.light;
    const auto target = emitter::sample_position(light, u);
    const auto delta = target - v.point;
    if (dot(v.ng, delta) <= 0.0f) return {};
    const float r2 = dot(delta, delta);
    const auto wi = delta * cuda_render_math::rsqrt(r2);
    const float pl = light_pdf(light, wi, r2);
    const auto local = to_local(v.frame, wi);
    if (!(pl > 0.0f && local.z > 0.0f) || blocked(v.origin, target)) return {};
    const float w = mis_weight(pl, v.proposal.pdf(local));
    const auto f = v.proposal.eon.eval(v.proposal.wo, local, bsdf::TransportMode::radiance);
    return cwise_mul(light.radiance, f) * (w * local.z / pl);
}

struct Path
{
    vec3f direct{}, indirect{};
    __device__ void add(unsigned bounces, vec3f value)
    {
        if (bounces < 2) direct += value;
        else indirect += value;
    }
};

__device__ Path trace_path(Ray ray, pcg32& directions, pcg32& lights)
{
    Path path;
    const bool nee = params.integrator == Integrator::nee_mis;
    vec3f beta{1.0f};
    float previous_pdf = 0.0f;
    // point は直前の真の交点．始点の数値オフセットを光源の PDF に含めない．
    vec3f point = ray.origin;
    for (unsigned depth = 0; ; ++depth)
    {
        const float t = light_distance(params.light, point, ray.direction);
        // 上限回数の BSDF 標本から光源への接続も残す（NEE の相補重み）．
        if (depth == params.max_bounces && t == 0.0f) break;
        const float end = t > 0.0f ? t - dot(ray.origin - point, ray.direction) : FLT_MAX;
        if (!(end > 0.0f)) break;
        optixTraverse(params.traversable, cuda_interop::to_cuda(ray.origin),
            cuda_interop::to_cuda(ray.direction), 0.0f, end, 0.0f, OptixVisibilityMask(255),
            OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0);
        if (!optixHitObjectIsHit())
        {
            if (t > 0.0f && dot(params.light.normal, ray.direction) < 0.0f)
            {
                const float w = nee && depth > 0
                    ? mis_weight(previous_pdf, light_pdf(params.light, ray.direction, t * t)) : 1.0f;
                path.add(depth, cwise_mul(beta, params.light.radiance) * w);
            }
            break;
        }
        if (depth == params.max_bounces) break;
        const auto v = vertex(-ray.direction);
        if (!(v.proposal.wo.z > 0.0f)) break;
        if (nee)
        {
            const auto direct = next_event(v, {lights.next_1d_open(), lights.next_1d_open()});
            path.add(depth + 1, cwise_mul(beta, direct));
        }

        const auto sample = v.proposal.sample({directions.next_1d_open(), directions.next_1d_open()});
        if (!(sample.probability > 0.0f)) break;
        const auto wi = normalize(to_world(v.frame, sample.wi));
        // 幾何面の下への反射は寄与 0．再抽選で PDF を変えない．
        if (dot(wi, v.ng) <= 0.0f) break;
        beta = cwise_mul(beta, sample.weight);
        previous_pdf = sample.probability;
        point = v.point;
        ray = {v.origin, wi};
    }
    return path;
}

// 標本番号ごとに初期値を分ける．終了深度，NEE の有無，バッチ分割に依存させない．
__device__ std::uint64_t sample_seed(unsigned sample)
{
    auto z = params.seed + (std::uint64_t{sample} + 1) * 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
} // namespace

extern "C" __global__ void __raygen__eon()
{
    const auto index = optixGetLaunchIndex();
    const auto pixel = std::uint64_t{index.y} * params.width + index.x;
    const auto ray = camera::generate_ray(params.camera, (index.x + 0.5f) / params.width,
        (index.y + 0.5f) / params.height);
    Pixel result = params.first ? params.pixels[pixel] : Pixel{};
    for (unsigned i = 0; i < params.count; ++i)
    {
        const auto sample = params.first + i;
        const auto seed = sample_seed(sample);
        pcg32 directions(seed, pixel);
        pcg32 lights(seed, pixel | (std::uint64_t{1} << 62));
        const auto path = trace_path(ray, directions, lights);
        const float inv = 1.0f / static_cast<float>(sample + 1);
        result.beauty.add(path.direct + path.indirect, inv);
        result.indirect.add(path.indirect, inv);
    }
    params.pixels[pixel] = result;
}

extern "C" __global__ void __miss__black() {}

extern "C" __global__ void __closesthit__eon()
{
    const auto& mesh = params.surfaces.meshes[params.surfaces.instances[optixGetInstanceId()].mesh_index];
    const auto primitive = optixGetPrimitiveIndex();
    const auto* face = mesh.vertex_indices + 3ull * primitive;
    const auto hit = optix_scene::device::triangle_hit(mesh.positions[face[0]],
        mesh.positions[face[1]], mesh.positions[face[2]], mesh.geometric_normals[primitive], true);
    auto ns = hit.normal;
    if (mesh.shading_normals)
    {
        const auto uv = optixGetTriangleBarycentrics();
        const auto* n = mesh.shading_normals;
        const auto local = n[face[0]] * (1.0f - uv.x - uv.y) + n[face[1]] * uv.x + n[face[2]] * uv.y;
        const auto world = cuda_interop::from_cuda(optixTransformNormalFromObjectToWorldSpace(
            cuda_interop::to_cuda(local)));
        vec3f candidate{};
        if (try_normalize(world, candidate)) ns = candidate;
    }
    optixSetPayload_0(__float_as_uint(hit.position.x));
    optixSetPayload_1(__float_as_uint(hit.position.y));
    optixSetPayload_2(__float_as_uint(hit.position.z));
    optixSetPayload_3(__float_as_uint(hit.normal.x));
    optixSetPayload_4(__float_as_uint(hit.normal.y));
    optixSetPayload_5(__float_as_uint(hit.normal.z));
    optixSetPayload_6(__float_as_uint(ns.x));
    optixSetPayload_7(__float_as_uint(ns.y));
    optixSetPayload_8(__float_as_uint(ns.z));
    optixSetPayload_9(__float_as_uint(hit.normal_offset));
}
