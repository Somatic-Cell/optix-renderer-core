#pragma once

#include <cuda_render_math/vector_geometry.hpp>
#include <cmath>

namespace renderer::polygonal_lighting::detail
{
using cuda_render_math::vec3f;

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f transmittance(vec3f sigma_t, float distance)
{
    return {::expf(-sigma_t.x * distance), ::expf(-sigma_t.y * distance), ::expf(-sigma_t.z * distance)};
}

// VolumeLTC の analyticTransmittanceTowardsEmitter と同じく，光源三角形の
// 3 頂点までの距離の最小値を代表距離とする．MC では実際の標本までの距離を使う．
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f kt_transmittance(vec3f sigma_t, vec3f a, vec3f b, vec3f c)
{
    return transmittance(sigma_t, ::sqrtf(::fminf(dot(a, a), ::fminf(dot(b, b), dot(c, c)))));
}
} // namespace renderer::polygonal_lighting::detail