#include "launch_params.hpp"

#include <cuda_render_math/cuda_vector_interop.hpp>
#include <cuda_render_math/vector_geometry.hpp>
#include <optix.h>

#include <cfloat>

extern "C"
{
// カメラを含む値を定数初期化し，デバイス変数の動的初期化を避ける．
__constant__ renderer::simple_raytracer::LaunchParams params{};
}

extern "C" __global__ void __raygen__camera()
{
    const uint3 index = optixGetLaunchIndex();
    // レイ生成には各画素の中心を [0, 1] に正規化した画像座標を渡す．
    const auto ray = renderer::camera::generate_ray(params.camera,
        (static_cast<float>(index.x) + 0.5f) / static_cast<float>(params.width),
        (static_cast<float>(index.y) + 0.5f) / static_cast<float>(params.height));
    unsigned int r = 0;
    unsigned int g = 0;
    unsigned int b = 0;
    optixTrace(params.traversable,
        cuda_render_math::cuda_interop::to_cuda(ray.origin),
        cuda_render_math::cuda_interop::to_cuda(ray.direction),
        0.0f, FLT_MAX, 0.0f, OptixVisibilityMask(255),
        OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0, r, g, b);

    const auto offset = static_cast<unsigned long long>(index.y) * params.width + index.x;
    params.pixels[offset] = {__uint_as_float(r), __uint_as_float(g), __uint_as_float(b)};
}

extern "C" __global__ void __miss__background()
{
    optixSetPayload_0(__float_as_uint(0.02f));
    optixSetPayload_1(__float_as_uint(0.03f));
    optixSetPayload_2(__float_as_uint(0.05f));
}

namespace
{
__device__ cuda_render_math::vec3f mesh_color(unsigned int id)
{
    // 24 ビットの範囲で色を巡回し，近いメッシュ番号にも異なる色を割り当てる．
    const unsigned int bits = 0x59c8f1u + 0x9e3779u * id;
    const auto channel = [](unsigned int byte) { return 0.12f + (0.80f / 255.0f) * (byte & 255u); };
    return {channel(bits >> 16), channel(bits >> 8), channel(bits)};
}

__device__ cuda_render_math::vec3f geometric_normal(const renderer::simple_raytracer::MeshHitData& mesh)
{
    using namespace cuda_render_math;
    const auto local = mesh.geometric_normals[optixGetPrimitiveIndex()];
    // 逆転置でローカルの表向きを運ぶ．背面から見ても，鏡映配置でも同じ規約で表示する．
    const auto world = optixTransformNormalFromObjectToWorldSpace(cuda_interop::to_cuda(local));
    return normalize_robust(cuda_interop::from_cuda(world));
}
} // namespace

extern "C" __global__ void __closesthit__triangle()
{
    using namespace renderer::simple_raytracer;
    const auto& mesh = *reinterpret_cast<const MeshHitData*>(optixGetSbtDataPointer());
    const auto color = params.visualization == Visualization::mesh_id
        ? mesh_color(mesh.mesh_id)
        : (geometric_normal(mesh) + cuda_render_math::vec3f(1.0f)) * 0.5f;
    optixSetPayload_0(__float_as_uint(color.x));
    optixSetPayload_1(__float_as_uint(color.y));
    optixSetPayload_2(__float_as_uint(color.z));
}
