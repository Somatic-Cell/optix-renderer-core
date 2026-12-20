#pragma once

#include <cuda_render_math/scalar_math.hpp>
#include <cuda_render_math/vector.hpp>

namespace renderer::bsdf
{
// Schlick 近似
[[nodiscard]] CUDA_RENDER_MATH_HD inline float schlick_weight(float cos_theta) noexcept
{
    const float x = 1.0f - cuda_render_math::saturate(cuda_render_math::abs(cos_theta));
    const float x2 = x * x;
    return x2 * x2 * x;
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline float fresnel_schlick(float cos_theta, float f0) noexcept
{
    return f0 + (1.0f - f0) * schlick_weight(cos_theta);
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline cuda_render_math::vec3f fresnel_schlick(
    float cos_theta, cuda_render_math::vec3f f0) noexcept
{
    return f0 + (1.0f - f0) * schlick_weight(cos_theta);
}

// 非偏光の誘電体界面．eta は内側 / 外側の屈折率比（正）
// 外向きの界面法線に対して cos_theta が負なら内側からの入射
[[nodiscard]] CUDA_RENDER_MATH_HD inline float fresnel_dielectric(float cos_theta, float eta) noexcept
{
    if (eta == 1.0f) return 0.0f;
    if (cos_theta < 0.0f) eta = 1.0f / eta;
    const float c = cuda_render_math::saturate(cuda_render_math::abs(cos_theta));

    // k = (eta cos(theta_t))^2．eta が 1 に近いときの差を因数分解する．
    const float k = cuda_render_math::fma(c, c, (eta - 1.0f) * (eta + 1.0f));
    if (k <= 0.0f) return 1.0f; // 全反射
    const float t = cuda_render_math::sqrt(k);
    const float e = eta * eta * c;
    const float rs = (c - t) / (c + t);
    const float rp = (e - t) / (e + t);
    return 0.5f * (rs * rs + rp * rp);
}
} // namespace renderer::bsdf