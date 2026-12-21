#pragma once

#include <cuda_render_math/orthonormal_basis.hpp>
#include <cfloat>

namespace renderer::interaction
{
// ns は単位法線．補間・非一様スケールで接線 t に混入した法線成分を除く．
// 右手系を保つため，法線マップ固有の Y 反転や鏡映の符号はここには含めない．
[[nodiscard]] CUDA_RENDER_MATH_HD inline bool try_shading_frame(
    cuda_render_math::vec3f ns, cuda_render_math::vec3f t,
    cuda_render_math::orthonormal_basis3f& frame) noexcept
{
    using namespace cuda_render_math;
    auto b = cross(ns, t);
    const float b2 = dot(b, b);
    if (b2 >= FLT_MIN && b2 <= FLT_MAX)
        b *= cuda_render_math::rsqrt(b2);
    else if (!try_normalize(b, b))
        return false;

    frame = {cross(b, ns), b, ns};
    return true;
}
} // namespace renderer::interaction
