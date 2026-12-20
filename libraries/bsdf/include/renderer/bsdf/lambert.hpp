#pragma once

#include <renderer/bsdf/bsdf_sample.hpp>
#include <renderer/sampling/geometry.hpp>
#include <cuda_render_math/scalar_math.hpp>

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

// wo, wi は両方とも面から外へ向かう局所単位ベクトル．表裏は同じ反射率で，透過しない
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
        cuda_render_math::vec3f wo, 
        cuda_render_math::vec3f wi, 
        TransportMode
    ) const noexcept
    {
        if (!same_hemisphere(wo.z, wi.z)) return 0.0f;
        return sampling::cosine_hemisphere_pdf(cuda_render_math::abs(wi.z));
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD BsdfSample sample(
        cuda_render_math::vec3f wo, 
        BsdfSampleInput u, 
        TransportMode
    ) const noexcept
    {
        if (wo.z == 0.0f) return {};

        // 表裏の選択は両面 Lambert の規約に従う
        auto wi = sampling::sample_cosine_hemisphere(u.direction);
        const float probability = sampling::cosine_hemisphere_pdf(wi.z);
        wi.z = cuda_render_math::copysign(wi.z, wo.z);
        return {wi, reflectance, probability, DirectionMeasure::solid_angle, ScatteringEvent::reflection};
    }

private:
    [[nodiscard]] CUDA_RENDER_MATH_HD static constexpr bool same_hemisphere(
        float a, 
        float b
    ) noexcept
    {
        return (a > 0.0f && b > 0.0f) || (a < 0.0f && b < 0.0f);
    }
};
} // namespace renderer::bsdf
