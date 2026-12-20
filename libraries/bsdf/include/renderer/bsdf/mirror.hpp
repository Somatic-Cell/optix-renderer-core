#pragma once

#include <renderer/bsdf/bsdf_sample.hpp>

namespace renderer::bsdf
{
// 両面の完全鏡面反射．反射率は入射角に依存しない線形 RGB 値
struct Mirror
{
    cuda_render_math::vec3f reflectance;

    // 離散事象なので立体角測度の BRDF と PDF はともに 0
    [[nodiscard]] CUDA_RENDER_MATH_HD constexpr cuda_render_math::vec3f eval(
        cuda_render_math::vec3f, cuda_render_math::vec3f, TransportMode) const noexcept
    {
        return {};
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD constexpr float pdf(
        cuda_render_math::vec3f, cuda_render_math::vec3f, TransportMode) const noexcept
    {
        return 0.0f;
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD constexpr BsdfSample sample(
        cuda_render_math::vec3f wo, BsdfSampleInput, TransportMode) const noexcept
    {
        if (wo.z == 0.0f) return {};
        return {{-wo.x, -wo.y, wo.z}, reflectance, 1.0f,
            DirectionMeasure::discrete, ScatteringEvent::reflection};
    }
};
} // namespace renderer::bsdf