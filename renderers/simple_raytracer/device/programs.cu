#include "launch_params.hpp"
#include <renderer/optix_scene/triangle_hit.cuh>
#include <renderer/optix_scene/material_sampling.cuh>
#include <renderer/bsdf/eon.hpp>
#include <renderer/bsdf/metallic_roughness.hpp>
#include <renderer/bsdf/mirror.hpp>
#include <renderer/interaction/shading_frame.hpp>
#include <renderer/sampling/geometry.hpp>
#include <renderer/interaction/surface_interaction.hpp>
#include <cuda_render_math/cuda_vector_interop.hpp>
#include <cuda_sampling/random/pcg32.hpp>
#include <optix.h>
#include <cuda_runtime.h>

#include <cfloat>

extern "C"
{
__constant__ renderer::simple_raytracer::LaunchParams params{};
}

namespace
{
using namespace cuda_render_math;
using namespace renderer;
using simple_raytracer::Visualization;
namespace sbt = simple_raytracer::sbt;

struct TriangleId
{
    unsigned int instance;
    unsigned int primitive;
};

// メッシュ ID を元にメッシュ可視化時の色を決める
__device__ vec3f id_color(unsigned int id)
{
    const unsigned int bits = 0x59c8f1u + 0x9e3779u * id;
    const auto channel = [](unsigned int byte) { return 0.12f + (0.80f / 255.0f) * (byte & 255u); };
    return {channel(bits >> 16), channel(bits >> 8), channel(bits)};
}

// 可視性を調べる
__device__ bool visible(
    vec3f origin, 
    vec3f target, 
    TriangleId source, 
    TriangleId destination
)
{
    constexpr float before_endpoint = 0x1.fffffep-1f;
    // direction の長さを保つと，パラメータ 1 が終点になる
    optixTraverse(
        params.traversable, 
        cuda_interop::to_cuda(origin), 
        cuda_interop::to_cuda(target - origin),
        FLT_MIN, 
        before_endpoint, 
        0.0f, 
        OptixVisibilityMask(255), 
        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT,
        sbt::shadow, sbt::ray_count, 0,
        source.instance, source.primitive, 
        destination.instance, destination.primitive
    );
    
    return !optixHitObjectIsHit();
}

__device__ vec3f light_position(
    const optix_scene::InstanceData& instance,
    const optix_scene::TriangleMeshView& mesh, 
    unsigned int primitive, 
    vec2f u
)
{
    const auto* face = mesh.vertex_indices + 3ull * primitive;

    const auto p0 = mesh.positions[face[0]];
    const auto p1 = mesh.positions[face[1]];
    const auto p2 = mesh.positions[face[2]];

    const auto bary = sampling::sample_uniform_triangle(u);
    const float b1 = bary.y;
    const float b2 = bary.z;

    const auto e1 = p1 - p0;
    const auto e2 = p2 - p0;

    const vec3f local{
        __fadd_rn(p0.x, __fmaf_rn(b1, e1.x, b2 * e2.x)),
        __fadd_rn(p0.y, __fmaf_rn(b1, e1.y, b2 * e2.y)),
        __fadd_rn(p0.z, __fmaf_rn(b1, e1.z, b2 * e2.z))};

    const auto& t = instance.object_to_world;

    // 交点復元と同じ順序で，平行移動を最後に加える．
    const auto component = [&](int row, float translation)
    {
        return 
            __fadd_rn(translation, __fmaf_rn(t.linear(row, 0), local.x,
            __fmaf_rn(t.linear(row, 1), local.y, t.linear(row, 2) * local.z)));
    };
    return {component(0, t.translation.x), component(1, t.translation.y), component(2, t.translation.z)};
}

__device__ vec3f light_normal(
    const optix_scene::InstanceData& instance,
    const optix_scene::TriangleMeshView& mesh,
    unsigned int primitive)
{
    const auto n = transform_normal_from_inverse(
        instance.world_to_object, mesh.geometric_normals[primitive]);
    const float n2 = dot(n, n);
    return (n2 >= FLT_MIN && n2 <= FLT_MAX) ? n * rsqrtf(n2) : normalize_robust(n);
}

// BSDF の選択と交点ごとの準備をループの外で済ませる．
// eval は余弦を含まない BRDF を返す．面積測度と立体角測度の変換はここで行う．
template<class Eval>
__device__ vec3f sample_mesh_lights(
    const interaction::SurfaceInteraction& surface,
    TriangleId source,
    vec3f side,
    vec3f origin,
    std::uint64_t pixel_index,
    Eval eval)
{
    cuda_sampling::pcg32 rng(params.direct.seed, pixel_index);
    vec3f sum{};

    const float sample_scale =
        static_cast<float>(params.lights.count)
        / static_cast<float>(params.direct.light_samples);

    for (unsigned int s = 0; s < params.direct.light_samples; ++s)
    {
        const auto light_id =
            emitter::uniform_index(rng, params.lights.count);

        const auto& light = params.lights.lights[light_id];

        const auto column =
            emitter::uniform_index(rng, light.triangle_count);

        const auto primitive = emitter::sample_alias(
            light.triangles, column, rng.next_uint32());

        const auto& instance =
            params.surfaces.instances[light.instance_index];

        const auto& mesh =
            params.surfaces.meshes[instance.mesh_index];

        const auto target = light_position(
            instance, mesh, primitive,
            {rng.next_1d(), rng.next_1d()});

        const auto delta = target - surface.position;
        const float r2 = dot(delta, delta);

        if (!(r2 > 0.0f)) continue;

        const auto wi = delta * rsqrtf(r2);

        if (dot(side, wi) <= 0.0f) continue;

        const float cos_i = dot(surface.shading_normal, wi);
        const auto f = eval(wi, cos_i);
        if (f.x == 0.0f && f.y == 0.0f && f.z == 0.0f) continue;

        const float cos_light = dot(light_normal(instance, mesh, primitive), -wi);
        const auto le =
            params.surfaces.materials[instance.material_index]
                .emission.eval(cos_light);

        const auto product = cwise_mul(f, le);

        if (product.x == 0.0f &&
            product.y == 0.0f &&
            product.z == 0.0f)
        {
            continue;
        }

        if (params.direct.shadows)
        {
            const auto start = dot(target - origin, side) > 0.0f
                ? origin : surface.position;

            if (!visible(start, target, source,
                {light.instance_index, primitive}))
            {
                continue;
            }
        }

        const float geometry =
            fabsf(cos_i) * fabsf(cos_light);

        const float weight =
            (geometry / optix_scene::pdf_area(light, primitive)) / r2;

        sum += product * (weight * sample_scale);
    }

    return sum;
}

// 完全鏡面では反射方向が一意に決まる．最初の交点の発光だけを評価する．
// 影用の any-hit で出発面と MASK の穴を除外し，最短交点まで探索する．
__device__ vec3f mirror_lighting(
    const interaction::SurfaceInteraction& surface, vec3f wo, TriangleId source,
    vec3f side, vec3f origin, vec3f reflectance)
{
    const auto frame = basis_from_unit_normal(surface.shading_normal);
    const auto sample = bsdf::Mirror{reflectance}.sample(
        to_local(frame, wo), {}, bsdf::TransportMode::radiance);
    const auto wi = to_world(frame, sample.wi);
    if (dot(side, wi) <= 0.0f) return {};

    // 終点は未定なので，除外する二つの ID に同じ出発面を渡す．
    auto end = source;
    optixTraverse(params.traversable, cuda_interop::to_cuda(origin), cuda_interop::to_cuda(wi),
        FLT_MIN, FLT_MAX, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE,
        sbt::shadow, sbt::ray_count, 0, source.instance, source.primitive, end.instance, end.primitive);
    if (!optixHitObjectIsHit()) return {};

    const auto& instance = params.surfaces.instances[optixHitObjectGetInstanceId()];
    const auto& mesh = params.surfaces.meshes[instance.mesh_index];
    const auto ng = light_normal(instance, mesh, optixHitObjectGetPrimitiveIndex());
    const auto le = params.surfaces.materials[instance.material_index].emission.eval(ng, -wi);
    return cwise_mul(sample.weight, le);
}

__device__ vec3f direct_lighting_at(
    const interaction::SurfaceInteraction& surface,
    vec3f wo,
    TriangleId source,
    const optix_scene::MaterialData& data,
    vec2f uv,
    vec3f tangent,
    float normal_offset,
    std::uint64_t pixel_index)
{
    if (params.lights.count == 0) return {};
    const float cos_o = dot(surface.shading_normal, wo);
    if (cos_o == 0.0f) return {};

    const auto color = optix_scene::device::base_color(data, uv, 0.0f);
    const auto side = dot(surface.geometric_normal, wo) >= 0.0f
        ? surface.geometric_normal : -surface.geometric_normal;
    const auto origin = params.direct.shadows || data.model == scene::MaterialModel::mirror
        ? optix_scene::device::shadow_origin(surface.position, side, normal_offset)
        : surface.position;

    // 黒い誘電体にも光沢反射がある．基底色だけで MR を除外しない．
    const vec3f rgb{color.x, color.y, color.z};
    if (data.model != scene::MaterialModel::metallic_roughness
        && rgb.x == 0.0f && rgb.y == 0.0f && rgb.z == 0.0f)
        return {};

    switch (data.model)
    {
    case scene::MaterialModel::lambert:
    {
        const bsdf::Lambert material{rgb};
        return sample_mesh_lights(surface, source, side, origin, pixel_index,
            [&](vec3f, float cos_i) {
                return material.eval_cosines(cos_o, cos_i, bsdf::TransportMode::radiance);
            });
    }
    case scene::MaterialModel::eon:
    {
        const auto view = bsdf::Eon{rgb, data.roughness.x}.prepare(cos_o);
        // 等方性なので接線基底を構築せず，wo の接平面成分を使う．
        const auto projected = wo - surface.shading_normal * cos_o;
        return sample_mesh_lights(surface, source, side, origin, pixel_index,
            [&](vec3f wi, float cos_i) { return view.eval(cos_i, dot(projected, wi)); });
    }
    case scene::MaterialModel::metallic_roughness:
    {
        const auto mr = optix_scene::device::metallic_roughness(data, uv, 0.0f);
        const bsdf::MetallicRoughness material{
            {__saturatef(rgb.x), __saturatef(rgb.y), __saturatef(rgb.z)}, mr.metallic, mr.roughness};

        // 異方性の軸は法線マップ適用後の接平面に射影する．
        // 等方性や退化した接線では法線だけから正規直交基底を作る．
        orthonormal_basis3f frame;
        const auto ns = surface.shading_normal;
        if (mr.roughness.x == mr.roughness.y || !interaction::try_shading_frame(ns, tangent, frame))
            frame = basis_from_unit_normal(ns);
        const auto local_wo = to_local(frame, wo);
        return sample_mesh_lights(surface, source, side, origin, pixel_index,
            [&](vec3f wi, float cos_i) {
                const vec3f local_wi{dot(frame.x, wi), dot(frame.y, wi), cos_i};
                return material.eval(local_wo, local_wi, bsdf::TransportMode::radiance);
            });
    }
    case scene::MaterialModel::mirror:
        return mirror_lighting(surface, wo, source, side, origin, rgb);
    }
    return {};
}

__device__ vec3f camera_value(const Ray& ray, std::uint64_t pixel_index)
{
    optixTraverse(params.traversable, cuda_interop::to_cuda(ray.origin), cuda_interop::to_cuda(ray.direction),
        0.0f, FLT_MAX, 0.0f, OptixVisibilityMask(255), OPTIX_RAY_FLAG_NONE,
        sbt::camera, sbt::ray_count, 0);
    if (!optixHitObjectIsHit())
        return params.visualization == Visualization::direct_lighting
            || params.visualization == Visualization::metallic_roughness ? vec3f{} : vec3f{0.02f, 0.03f, 0.05f};
    // 将来の SER はここで行う．重心座標や材質データは並べ替え後に取得する．
    const TriangleId hit{optixHitObjectGetInstanceId(), optixHitObjectGetPrimitiveIndex()};
    const auto& instance = params.surfaces.instances[hit.instance];
    if (params.visualization == Visualization::mesh_id) return id_color(instance.mesh_index);
    if (params.visualization == Visualization::instance_id) return id_color(hit.instance);
    if (params.visualization == Visualization::material_id)
    {
        const auto* materials = params.surfaces.materials;
        return id_color(materials ? materials[instance.material_index].source_index : instance.material_index);
    }

    // 入力値の確認には位置・法線・基底色も光源表も不要．MASK は traversal で適用済み．
    if (params.visualization == Visualization::metallic_roughness)
    {
        const auto& data = params.surfaces.materials[instance.material_index];
        if (data.model != scene::MaterialModel::metallic_roughness) return {};
        vec2f uv{};
        if (data.metallic_texture || data.roughness_texture)
            uv = optix_scene::device::texture_coordinates(params.surfaces, instance.mesh_index,
                hit.primitive, optixHitObjectGetTriangleBarycentrics());
        const auto mr = optix_scene::device::metallic_roughness(data, uv, 0.0f);
        return {mr.roughness.x, mr.roughness.y, mr.metallic};
    }

    // optixInvoke の前に hit object から取得し，payload の数を増やさない
    const auto bary = optixHitObjectGetTriangleBarycentrics();
    unsigned int px{}, py{}, pz{}, gx{}, gy{}, gz{}, nx{}, ny{}, nz{}, offset{};
    optixInvoke(px, py, pz, gx, gy, gz, nx, ny, nz, offset);
    const vec3f ng{__uint_as_float(gx), __uint_as_float(gy), __uint_as_float(gz)};
    if (params.visualization == Visualization::geometric_normal) return ng * 0.5f + vec3f{0.5f};

    vec3f ns{__uint_as_float(nx), __uint_as_float(ny), __uint_as_float(nz)};
    // 頂点法線を幾何法線の半球に揃えるとき，従法線の向きは保持する．
    const float orientation = dot(ns, ng) < 0.0f ? -1.0f : 1.0f;
    ns *= orientation;
    const auto& tables = params.surfaces;
    if (!tables.materials) return ns * 0.5f + vec3f{0.5f};
    const auto& data = tables.materials[instance.material_index];
    const bool mapped = data.normal_texture != 0;
    const bool direct = params.visualization == Visualization::direct_lighting;
    const bool needs_uv = mapped || (direct &&
        (data.base_color_texture || data.metallic_texture || data.roughness_texture));
    const bool needs_tangent = mapped || (direct && data.roughness.x != data.roughness.y);
    vec2f uv{};
    vec4f tangent{};
    if (needs_uv || needs_tangent)
    {
        const auto* face = tables.meshes[instance.mesh_index].vertex_indices + 3ull * hit.primitive;
        if (needs_uv)
            uv = optix_scene::device::texture_coordinates(tables.texcoords[instance.mesh_index], face, bary);
        // 定数の異方性材質は UV がなくても既存の接線を使える．
        if (needs_tangent)
            tangent = optix_scene::device::world_tangent(tables, instance, face, bary);
        if (mapped)
        {
            const auto local = optix_scene::device::tangent_space_normal(data, uv, 0.0f);
            ns = optix_scene::device::mapped_normal(instance, tangent, ng, ns, orientation, local);
        }
    }
    if (params.visualization == Visualization::shading_normal) return ns * 0.5f + vec3f{0.5f};
    const interaction::SurfaceInteraction surface{
        {__uint_as_float(px), __uint_as_float(py), __uint_as_float(pz)}, ng, ns};
    const auto le = data.emission.eval(ng, -ray.direction);
    // 発光する表面も，同じ材質に設定された反射率で直接照明を反射する．
    return le + direct_lighting_at(surface, -ray.direction, hit, data, uv,
        vec3f{tangent}, __uint_as_float(offset), pixel_index);
}
} // namespace

extern "C" __global__ void __raygen__camera()
{
    const uint3 index = optixGetLaunchIndex();
    const auto pixel = static_cast<std::uint64_t>(index.y) * params.width + index.x;
    const auto ray = renderer::camera::generate_ray(params.camera,
        (static_cast<float>(index.x) + 0.5f) / static_cast<float>(params.width),
        (static_cast<float>(index.y) + 0.5f) / static_cast<float>(params.height));
    const auto value = camera_value(ray, pixel);
    params.pixels[pixel] = {value.x, value.y, value.z};
}

// raygen が hit object の状態を調べる．背景の処理はそこで行う．
extern "C" __global__ void __miss__background() {}

extern "C" __global__ void __closesthit__triangle()
{
    using namespace cuda_render_math;
    const auto& instance = params.surfaces.instances[optixGetInstanceId()];
    const auto& mesh = params.surfaces.meshes[instance.mesh_index];
    const auto primitive = optixGetPrimitiveIndex();
    const auto* face = mesh.vertex_indices + 3ull * primitive;
    const auto hit = renderer::optix_scene::device::triangle_hit(mesh.positions[face[0]],
        mesh.positions[face[1]], mesh.positions[face[2]], mesh.geometric_normals[primitive],
        params.visualization == Visualization::direct_lighting
            && (params.direct.shadows || params.surfaces.materials[instance.material_index].model
                == renderer::scene::MaterialModel::mirror));
    auto normal = hit.normal;
    if (mesh.shading_normals && params.visualization != Visualization::geometric_normal)
    {
        const auto uv = optixGetTriangleBarycentrics();
        const auto local = mesh.shading_normals[face[0]] * (1.0f - uv.x - uv.y)
            + mesh.shading_normals[face[1]] * uv.x + mesh.shading_normals[face[2]] * uv.y;
        const auto world = cuda_interop::from_cuda(optixTransformNormalFromObjectToWorldSpace(cuda_interop::to_cuda(local)));
        vec3f candidate{};
        if (try_normalize(world, candidate)) normal = candidate;
    }
    optixSetPayload_0(__float_as_uint(hit.position.x));
    optixSetPayload_1(__float_as_uint(hit.position.y));
    optixSetPayload_2(__float_as_uint(hit.position.z));
    optixSetPayload_3(__float_as_uint(hit.normal.x));
    optixSetPayload_4(__float_as_uint(hit.normal.y));
    optixSetPayload_5(__float_as_uint(hit.normal.z));
    optixSetPayload_6(__float_as_uint(normal.x));
    optixSetPayload_7(__float_as_uint(normal.y));
    optixSetPayload_8(__float_as_uint(normal.z));
    optixSetPayload_9(__float_as_uint(hit.normal_offset));
}

namespace
{
__device__ bool shadow_endpoint()
{
    const auto instance = optixGetInstanceId();
    const auto primitive = optixGetPrimitiveIndex();
    // 両端の三角形だけを除外する．同じ発光メッシュの別の面は遮蔽物になる．
    return (instance == optixGetPayload_0() && primitive == optixGetPayload_1())
        || (instance == optixGetPayload_2() && primitive == optixGetPayload_3());
}

__device__ bool passes_alpha_mask()
{
    const auto& tables = params.surfaces;
    return optix_scene::device::passes_alpha_mask(tables, tables.instances[optixGetInstanceId()],
        optixGetPrimitiveIndex(), optixGetTriangleBarycentrics(), 0.0f);
}
} // namespace

extern "C" __global__ void __anyhit__masked_camera()
{
    if (!passes_alpha_mask()) optixIgnoreIntersection();
}

extern "C" __global__ void __anyhit__shadow()
{
    if (shadow_endpoint()) optixIgnoreIntersection();
}

extern "C" __global__ void __anyhit__masked_shadow()
{
    if (shadow_endpoint() || !passes_alpha_mask()) optixIgnoreIntersection();
}