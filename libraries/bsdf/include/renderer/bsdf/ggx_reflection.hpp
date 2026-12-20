#pragma once

#include <renderer/bsdf/bsdf_sample.hpp>
#include <renderer/bsdf/fresnel.hpp>
#include <renderer/bsdf/microfacet/ggx.hpp>

namespace renderer::bsdf
{
// 両面の単一散乱 GGX 反射ローブ．F0 は線形 RGB の垂直入射反射率
// 両軸の幅が正なら連続分布，両方 0 なら完全鏡面．片軸のみ 0 の特異分布は未対応
struct GgxReflection
{
    GgxDistribution distribution;
    vec3f f0;

    // 余弦を含まない BRDF．完全鏡面は立体角測度の eval と pdf に寄与しない
    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f eval(vec3f wo, vec3f wi, TransportMode) const noexcept
    {
        if (!orient(wo, wi) || !distribution.is_continuous()) return {};
        const auto m = normalize(wo + wi);
        const auto f = fresnel_schlick(dot(wo, m), f0);
        return f * (distribution.d(m) * distribution.visibility(wo, wi));
    }

    // 可視法線の密度に 1 / (4 |wo・m|) を掛け，内積を約分する
    // 逆方向の密度が必要なときは wo と wi を入れ替えて評価する
    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wo, vec3f wi, TransportMode) const noexcept
    {
        if (!orient(wo, wi) || !distribution.is_continuous()) return 0.0f;
        const auto m = normalize(wo + wi);
        return 0.25f * distribution.d(m) / distribution.projected_area(wo);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD BsdfSample sample(
        vec3f wo, BsdfSampleInput u, TransportMode) const noexcept
    {
        if (wo.z == 0.0f) return {};
        if (distribution.is_smooth())
        {
            return {{-wo.x, -wo.y, wo.z}, fresnel_schlick(wo.z, f0), 1.0f,
                DirectionMeasure::discrete, ScatteringEvent::reflection};
        }

        const float side = cuda_render_math::copysign(1.0f, wo.z);
        wo *= side;
        const auto m = distribution.sample_visible_normal(wo, u.direction);
        const float cos_m = dot(wo, m);
        const auto wi = (2.0f * cos_m) * m - wo;
        // 可視法線を反射しても，方向が表面の裏に出る場合がある．再抽選はしない
        if (wi.z <= 0.0f) return {};

        const float area = distribution.projected_area(wo);
        const float probability = 0.25f * distribution.d(m) / area;
        // f cos_i / p = F G2 / G1(wo)．鋭いピークの D を相殺してから計算する
        const float ratio = 4.0f * wi.z * area * distribution.visibility(wo, wi);
        return {wi * side, fresnel_schlick(cos_m, f0) * ratio, probability,
            DirectionMeasure::solid_angle, ScatteringEvent::reflection};
    }

private:
    // 表裏で同じ分布を使う．両方向をともに反転しても異方性の軸は変わらない
    [[nodiscard]] CUDA_RENDER_MATH_HD static bool orient(vec3f& wo, vec3f& wi) noexcept
    {
        if (wo.z < 0.0f)
        {
            wo = -wo;
            wi = -wi;
        }
        return wo.z > 0.0f && wi.z > 0.0f;
    }
};
} // namespace renderer::bsdf