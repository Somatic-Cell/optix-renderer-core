#pragma once

#include <cuda_render_math/vector_geometry.hpp>

namespace renderer::emitter
{
// 幾何法線で発光面の表裏を判定する．反射特性とは独立して評価できる
struct DiffuseEmission
{
    cuda_render_math::vec3f radiance{};
    bool two_sided = false;

    [[nodiscard]] CUDA_RENDER_MATH_HD
    cuda_render_math::vec3f eval(
        cuda_render_math::vec3f geometric_normal,
        cuda_render_math::vec3f direction_from_light
    ) const noexcept
    {
        return eval(cuda_render_math::dot(
            geometric_normal, direction_from_light));
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD
    cuda_render_math::vec3f eval(float cos_theta) const noexcept
    {
        return two_sided || cos_theta > 0.0f
            ? radiance
            : cuda_render_math::vec3f{};
    }
};
} // namespace renderer::emitter
