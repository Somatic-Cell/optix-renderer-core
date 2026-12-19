#pragma once

#include <renderer/bsdf/bsdf_sample.hpp>
#include <cuda_render_math/scalar_math.hpp>

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace renderer::bsdf
{
inline void validate_reflectance(cuda_render_math::vec3f value)
{
    const auto valid = [](float x) { return x >= 0.0f && x <= 1.0f; };
    if (!(valid(value.x) && valid(value.y) && valid(value.z)))
        throw std::invalid_argument("Lambert reflectance must be in [0, 1] in each channel");
}

// wo, wi は両方とも面から外へ向かう局所単位ベクトル．表裏は同じ反射率で，透過しない．
struct Lambert
{
    cuda_render_math::vec3f reflectance;

    // eval は余弦を掛ける前の BRDF を返す．
    [[nodiscard]] CUDA_RENDER_MATH_HD 
    cuda_render_math::vec3f eval(
        cuda_render_math::vec3f wo, 
        cuda_render_math::vec3f wi, 
        TransportMode           mode
    ) const noexcept
    {
        return eval_cosines(wo.z, wi.z, mode);
    }

    // Lambert は局所座標の z 成分だけで評価できる
    [[nodiscard]] CUDA_RENDER_MATH_HD
    cuda_render_math::vec3f eval_cosines(
        float cos_o,
        float cos_i,
        TransportMode
    ) const noexcept
    {
        return same_hemisphere(cos_o, cos_i)
            ? reflectance * std::numbers::inv_pi_v<float>
            : cuda_render_math::vec3f{};
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(
        cuda_render_math::vec3f wo, cuda_render_math::vec3f wi, TransportMode) const noexcept
    {
        return same_hemisphere(wo.z, wi.z) ? cuda_render_math::abs(wi.z) * std::numbers::inv_pi_v<float>
                                           : 0.0f;
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD BsdfSample sample(
        cuda_render_math::vec3f wo, BsdfSampleInput u, TransportMode mode) const noexcept
    {
        if (wo.z == 0.0f) return {};

        // 単位円板の面積一様サンプルを，wo のある半球へ投影する．
        const float r = cuda_render_math::sqrt(u.direction.x);
        const float phi = 2.0f * std::numbers::pi_v<float> * u.direction.y;
        const float z = cuda_render_math::copysign(cuda_render_math::sqrt(1.0f - u.direction.x), wo.z);
        const cuda_render_math::vec3f wi{r * ::cosf(phi), r * ::sinf(phi), z};
        return {wi, reflectance, pdf(wo, wi, mode), DirectionMeasure::solid_angle, ScatteringEvent::reflection};
    }

private:
    [[nodiscard]] CUDA_RENDER_MATH_HD static constexpr bool same_hemisphere(float a, float b) noexcept
    {
        return (a > 0.0f && b > 0.0f) || (a < 0.0f && b < 0.0f);
    }
};
} // namespace renderer::bsdf
