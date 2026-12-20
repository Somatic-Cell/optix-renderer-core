#pragma once

#include <renderer/sampling/geometry.hpp>
#include <cuda_render_math/scalar_math.hpp>
#include <cuda_render_math/vector_geometry.hpp>

#include <numbers>

namespace renderer::bsdf
{
using cuda_render_math::vec2f;
using cuda_render_math::vec3f;

// 接線を X，従法線を Y とする局所座標系
// 分布は +Z 側で評価し，表裏の選択は BSDF 側が行う
struct GgxDistribution
{
    // GGX は常に連続分布とし，構築時に各軸の幅に下限を設ける
    static constexpr float min_alpha = 1.0e-4f;

    CUDA_RENDER_MATH_HD explicit constexpr GgxDistribution(vec2f alpha) noexcept
        : alpha_{(cuda_render_math::max)(alpha.x, min_alpha),
                 (cuda_render_math::max)(alpha.y, min_alpha)}
    {}

    // metallic-roughness の知覚的粗さ (roughness) を GGX のパラメータに変換
    [[nodiscard]] CUDA_RENDER_MATH_HD static constexpr
    GgxDistribution from_roughness(vec2f roughness) noexcept
    {
        return GgxDistribution{cwise_mul(roughness, roughness)};
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD constexpr vec2f alpha() const noexcept
    {
        return alpha_;
    }

    // 異方性 Trowbridge-Reitz NDF
    [[nodiscard]] CUDA_RENDER_MATH_HD float d(vec3f m) const noexcept
    {
        if (m.z <= 0.0f) return 0.0f;
        const float ix = 1.0f / alpha_.x;
        const float iy = 1.0f / alpha_.y;
        const vec3f q{m.x * ix, m.y * iy, m.z};
        const float inv = 1.0f / dot(q, q);
        return std::numbers::inv_pi_v<float> * (ix * inv) * (iy * inv);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD float projected_area(vec3f w) const noexcept
    {
        return 0.5f * (w.z + stretched_length(w));
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD float smith_g1(vec3f w) const noexcept
    {
        return w.z > 0.0f ? w.z / projected_area(w) : 0.0f;
    }

    // Height-correlated Smith の G2 / (4 cos_o cos_i)
    // G2 = 1 / (1 + Lambda(wo) + Lambda(wi)) の cos を約分したあとのかたち
    [[nodiscard]] CUDA_RENDER_MATH_HD float visibility(vec3f wo, vec3f wi) const noexcept
    {
        if (wo.z <= 0.0f || wi.z <= 0.0f) return 0.0f;
        const float denominator = wi.z * stretched_length(wo) + wo.z * stretched_length(wi);
        return 0.5f / denominator;
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD float smith_g2(vec3f wo, vec3f wi) const noexcept
    {
        return (4.0f * wo.z * wi.z) * visibility(wo, wi);
    }

    // 可視法線 m の立体角密度．反射方向への変数変換は含めない
    [[nodiscard]] CUDA_RENDER_MATH_HD float visible_normal_pdf(vec3f wo, vec3f m) const noexcept
    {
        const float cos_m = dot(wo, m);
        if (wo.z <= 0.0f || cos_m <= 0.0f) return 0.0f;
        return d(m) * (cos_m / projected_area(wo));
    }

    // Dupuy & Benyoub (2023), Sampling Visible GGX Normals with Spherical Caps
    // u.x は方位角，u.y は球冠の高さを選ぶ [0, 1) の一様サンプル
    // 分布が定義されない場合と，丸めで可視域を外れた場合は零ベクトルを返す
    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f sample_visible_normal(vec3f wo, vec2f u) const noexcept
    {
        if (wo.z <= 0.0f) return {};
        const vec3f v = normalize(stretch(wo));
        const float z = (cuda_render_math::min)(v.z, 1.0f);
        const auto cap = sampling::sample_uniform_cone({u.y, u.x}, -z);

        // 半ベクトル v + cap の Z は，球冠の縁で桁落ちしない形で計算する
        // 逆変換後に一度だけ正規化すればよい
        const vec3f h{v.x + cap.x, v.y + cap.y, (1.0f - u.y) * (1.0f + z)};
        const auto m = normalize(stretch(h));
        return dot(wo, m) > 0.0f ? m : vec3f{};
    }

private:
    vec2f alpha_;

    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f stretch(vec3f w) const noexcept
    {
        return {alpha_.x * w.x, alpha_.y * w.y, w.z};
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD float stretched_length(vec3f w) const noexcept
    {
        return cuda_render_math::sqrt(length_squared(stretch(w)));
    }
};
} // namespace renderer::bsdf