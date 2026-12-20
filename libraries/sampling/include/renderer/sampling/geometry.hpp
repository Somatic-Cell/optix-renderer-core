#pragma once

#include <cuda_render_math/scalar_math.hpp>
#include <cuda_render_math/vector.hpp>

#include <cmath>
#include <numbers>

namespace renderer::sampling
{
using cuda_render_math::vec2f;
using cuda_render_math::vec3f;

// 入力 u は [0, 1)^2 の一様サンプル
// 方向は +Z を極軸とする局所単位ベクトル．方向の PDF は立体角測度で表す
namespace detail
{
[[nodiscard]] CUDA_RENDER_MATH_HD inline 
vec2f polar(float radius, float phi) noexcept
{
#if defined(__CUDA_ARCH__)
    float s, c;
    ::sincosf(phi, &s, &c);
    return {radius * c, radius * s};
#else
    return {
        radius * std::cos(phi), 
        radius * std::sin(phi)
    };
#endif
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline 
vec3f spherical_cap(float d, float azimuth) noexcept
{
    const float radius = cuda_render_math::sqrt(d * (2.0f - d));
    const auto xy = polar(radius, 2.0f * std::numbers::pi_v<float> * azimuth);
    return vec3f{xy, 1.0f - d};
}
} // namespace detail

// 単位円板の面積一様サンプリング
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec2f sample_uniform_disk_polar(vec2f u) noexcept
{
    return detail::polar(cuda_render_math::sqrt(u.x), 2.0f * std::numbers::pi_v<float> * u.y);
}

// Concentric Mapping [Shirley and Chiu]
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec2f sample_uniform_disk_concentric(vec2f u) noexcept
{
    const float x = 2.0f * u.x - 1.0f;
    const float y = 2.0f * u.y - 1.0f;
    const bool swap = cuda_render_math::abs(x) < cuda_render_math::abs(y);
    const float r = swap ? y : x;
    if (r == 0.0f) return {};
    const float t = (swap ? x : y) / r;
    const auto p = detail::polar(r, (0.25f * std::numbers::pi_v<float>) * t);
    return swap ? vec2f{p.y, p.x} : p;
}

// 単位円板内での面積密度
[[nodiscard]] CUDA_RENDER_MATH_HD constexpr float uniform_disk_pdf() noexcept
{
    return std::numbers::inv_pi_v<float>;
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f sample_uniform_sphere(vec2f u) noexcept
{
    return detail::spherical_cap(2.0f * u.x, u.y);
}

[[nodiscard]] CUDA_RENDER_MATH_HD constexpr float uniform_sphere_pdf() noexcept
{
    return 0.25f * std::numbers::inv_pi_v<float>;
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f sample_uniform_hemisphere(vec2f u) noexcept
{
    return detail::spherical_cap(u.x, u.y);
}

[[nodiscard]] CUDA_RENDER_MATH_HD constexpr float uniform_hemisphere_pdf(float cos_theta) noexcept
{
    return cos_theta >= 0.0f ? 0.5f * std::numbers::inv_pi_v<float> : 0.0f;
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f sample_cosine_hemisphere(vec2f u) noexcept
{
    return vec3f{sample_uniform_disk_polar(u), cuda_render_math::sqrt(1.0f - u.x)};
}

[[nodiscard]] CUDA_RENDER_MATH_HD constexpr float cosine_hemisphere_pdf(float cos_theta) noexcept
{
    return cos_theta > 0.0f ? cos_theta * std::numbers::inv_pi_v<float> : 0.0f;
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f sample_uniform_cone(vec2f u, float cos_theta_max) noexcept
{
    if (!(cos_theta_max >= -1.0f && cos_theta_max < 1.0f)) return {};
    return detail::spherical_cap(u.x * (1.0f - cos_theta_max), u.y);
}

[[nodiscard]] CUDA_RENDER_MATH_HD constexpr float uniform_cone_pdf(
    float cos_theta, float cos_theta_max) noexcept
{
    return cos_theta_max >= -1.0f && cos_theta_max < 1.0f && cos_theta >= cos_theta_max
        ? (0.5f * std::numbers::inv_pi_v<float>) / (1.0f - cos_theta_max) : 0.0f;
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f sample_uniform_triangle(vec2f u) noexcept
{
    const float r = cuda_render_math::sqrt(u.x);
    return {1.0f - r, (1.0f - u.y) * r, u.y * r};
}

[[nodiscard]] CUDA_RENDER_MATH_HD constexpr float uniform_triangle_pdf(float area) noexcept
{
    return area > 0.0f ? 1.0f / area : 0.0f;
}
} // namespace renderer::sampling
