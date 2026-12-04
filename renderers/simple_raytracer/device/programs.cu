#include "launch_params.hpp"

#include <cuda_render_math/cuda_vector_interop.hpp>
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

extern "C" __global__ void __closesthit__triangle()
{
    const float2 barycentric = optixGetTriangleBarycentrics();
    optixSetPayload_0(__float_as_uint(1.0f - barycentric.x - barycentric.y));
    optixSetPayload_1(__float_as_uint(barycentric.x));
    optixSetPayload_2(__float_as_uint(barycentric.y));
}
