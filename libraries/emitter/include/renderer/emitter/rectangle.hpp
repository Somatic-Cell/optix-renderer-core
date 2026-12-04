#pragma once

#include <cuda_render_math/vector_geometry.hpp>

#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace renderer::emitter
{
struct RectangleSettings
{
    cuda_render_math::vec3f center{};
    cuda_render_math::vec3f half_u{0.5f, 0.0f, 0.0f};
    cuda_render_math::vec3f half_v{0.0f, 0.5f, 0.0f};
    cuda_render_math::vec3f color{1.0f};  // 線形 RGB
    float radiance_scale = 1.0f;
    bool enabled = true;                  // false でも矩形はシーン内の不透明な面として残る
};

// 発光は片面．半辺 u, v と同じ頂点順でインスタンスを配置する．
struct Rectangle
{
    cuda_render_math::vec3f center;
    cuda_render_math::vec3f half_u;
    cuda_render_math::vec3f half_v;
    cuda_render_math::vec3f normal;
    cuda_render_math::vec3f radiance;
    float area;

    // 単位正方形 [-1, 1]² の局所座標をワールド座標へ写す．
    [[nodiscard]] CUDA_RENDER_MATH_HD cuda_render_math::vec3f point(cuda_render_math::vec2f local) const noexcept
    {
        return center + half_u * local.x + half_v * local.y;
    }
};

[[nodiscard]] inline Rectangle prepare_rectangle(const RectangleSettings& settings)
{
    using namespace cuda_render_math;
    if (!is_all_finite(settings.center) || !is_all_finite(settings.half_u) || !is_all_finite(settings.half_v))
        throw std::invalid_argument("Rectangle center and half edges must be finite");

    const auto u = vector_cast<double>(settings.half_u);
    const auto v = vector_cast<double>(settings.half_v);
    const auto oriented_area = cross(u, v);
    const double quarter_area = length(oriented_area);
    const double area = 4.0 * quarter_area;
    if (!(area > 0.0 && area <= (std::numeric_limits<float>::max)()) || static_cast<float>(area) == 0.0f)
        throw std::invalid_argument("Rectangle area must be positive and representable as float");

    // float に丸めた回転軸の誤差を許す．長さを変えても判定が変わらないよう余弦を比較する．
    constexpr double tolerance = 32.0 * std::numeric_limits<float>::epsilon();
    if (std::abs(dot(u, v)) > tolerance * length(u) * length(v))
        throw std::invalid_argument("Rectangle half edges must be perpendicular");

    const auto color = settings.color;
    const auto scale = settings.radiance_scale;
    const auto radiance = color * scale;
    if (!(color.x >= 0.0f && color.y >= 0.0f && color.z >= 0.0f && scale >= 0.0f)
        || !is_all_finite(radiance))
        throw std::invalid_argument("Rectangle emission must be finite and nonnegative");

    return {settings.center, settings.half_u, settings.half_v,
        vector_cast<float>(oriented_area / quarter_area), settings.enabled ? radiance : vec3f{},
        static_cast<float>(area)};
}

// 発光面から見た反時計回りの外周．0 から順に左下，右下，右上，左上．
[[nodiscard]] CUDA_RENDER_MATH_HD inline constexpr cuda_render_math::vec2f unit_corner(unsigned int index) noexcept
{
    assert(index < 4);
    return {(index == 1 || index == 2) ? 1.0f : -1.0f, index < 2 ? -1.0f : 1.0f};
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline cuda_render_math::vec3f corner(
    const Rectangle& light, unsigned int index) noexcept
{
    return light.point(unit_corner(index));
}

// 単位正方形の一様サンプルを矩形へ写す．面積測度での密度は 1 / area．
[[nodiscard]] CUDA_RENDER_MATH_HD inline cuda_render_math::vec3f sample_position(
    const Rectangle& light, cuda_render_math::vec2f uv) noexcept
{
    return light.point(uv * 2.0f - 1.0f);
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline cuda_render_math::vec3f emitted_radiance(
    const Rectangle& light, cuda_render_math::vec3f direction_from_light) noexcept
{
    return cuda_render_math::dot(light.normal, direction_from_light) > 0.0f
        ? light.radiance : cuda_render_math::vec3f{};
}
} // namespace renderer::emitter
