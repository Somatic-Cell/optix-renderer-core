#pragma once

#include <renderer/interaction/shading_frame.hpp>

#include <cfloat>

namespace renderer::interaction
{

// 復号後のベクトルはワールド座標に変換した後に一度だけ正規化する
[[nodiscard]] CUDA_RENDER_MATH_HD inline 
cuda_render_math::vec3f decode_normal_rgb(
    cuda_render_math::vec3f rgb,    // linear RGB まで復元済みのテクスチャ情報
    float scale                     // normal map を適用する強さ
) noexcept
{
    return {
        (2.0f * rgb.x - 1.0f) * scale, 
        (2.0f * rgb.y - 1.0f) * scale, 
        2.0f * rgb.z - 1.0f
    };
}

// BC5 の XY は符号付きに変換済みのため，強度を掛ける前の値から正の Z を復元する
[[nodiscard]] CUDA_RENDER_MATH_HD inline 
cuda_render_math::vec3f decode_normal_xy(
    cuda_render_math::vec2f xy,     // どちらの成分も (-1, 1)
    float scale                     // normal map を適用する強さ
) noexcept
{
    const float z2 = 1.0f - dot(xy, xy);
    return {
        xy.x * scale, 
        xy.y * scale, 
        cuda_render_math::sqrt(z2 > 0.0f ? z2 : 0.0f)
    };
}

// ng と ns は同じ半球を向くワールド座標の単位法線．t は線形変換後の接線．
// sign は頂点の接線符号と配置ごとの符号の積
[[nodiscard]] CUDA_RENDER_MATH_HD inline 
cuda_render_math::vec3f mapped_shading_normal(
    cuda_render_math::vec3f ng, 
    cuda_render_math::vec3f ns, 
    cuda_render_math::vec3f t,
    float sign, 
    cuda_render_math::vec3f local
) noexcept
{
    using namespace cuda_render_math;
    orthonormal_basis3f frame;
    if (!try_shading_frame(ns, t, frame)) return ns;
    const auto n = frame.x * local.x + frame.y * (sign * local.y) + ns * local.z;
    // 不正なマップや裏側へ抜ける法線では，摂動前のシェーディング法線を使う．
    const float n2 = dot(n, n);
    if (!(n2 >= FLT_MIN && n2 <= FLT_MAX && local.z >= 0.0f && dot(n, ng) >= 0.0f))
        return ns;
    return n * cuda_render_math::rsqrt(n2);
}
} // namespace renderer::interaction
