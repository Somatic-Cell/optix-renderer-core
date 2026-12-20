#pragma once

#include <renderer/bsdf/bsdf_sample.hpp>
#include <renderer/bsdf/fresnel.hpp>
#include <renderer/bsdf/microfacet/ggx.hpp>

namespace renderer::bsdf
{
namespace detail
{
// Lambert と同じく，裏面では Z 成分の符号だけを反転して接線方向を保つ
[[nodiscard]] CUDA_RENDER_MATH_HD inline bool orient_reflection(vec3f& wo, vec3f& wi) noexcept
{
    if (wo.z < 0.0f)
    {
        wo.z = -wo.z;
        wi.z = -wi.z;
    }
    return wo.z > 0.0f && wi.z > 0.0f;
}

// 可視法線の密度に 1 / (4 |wo・m|) を掛け，内積を約分する
[[nodiscard]] CUDA_RENDER_MATH_HD inline float ggx_reflection_pdf(float d, float projected_area) noexcept
{
    return 0.25f * d / projected_area;
}

// +Z 側で標本を生成する．鋭いピークで wo + wi から法線を再構成せずに済むよう m も返す
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f sample_ggx_reflection(
    const GgxDistribution& distribution, vec3f wo, vec2f u, vec3f& m) noexcept
{
    m = distribution.sample_visible_normal(wo, u);
    return (2.0f * dot(wo, m)) * m - wo;
}
} // namespace detail

// 両面の単一散乱 GGX 反射ローブ．F0 は線形 RGB の垂直入射反射率
// 完全鏡面反射には Mirror を使う
struct GgxReflection
{
    GgxDistribution distribution;
    vec3f f0;

    // 余弦を含まない BRDF
    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f eval(vec3f wo, vec3f wi, TransportMode) const noexcept
    {
        if (!detail::orient_reflection(wo, wi)) return {};
        const auto m = normalize(wo + wi);
        const auto f = fresnel_schlick(dot(wo, m), f0);
        return f * (distribution.d(m) * distribution.visibility(wo, wi));
    }

    // 逆方向の密度が必要なときは wo と wi を入れ替えて評価する
    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wo, vec3f wi, TransportMode) const noexcept
    {
        if (!detail::orient_reflection(wo, wi)) return 0.0f;
        const auto m = normalize(wo + wi);
        return detail::ggx_reflection_pdf(distribution.d(m), distribution.projected_area(wo));
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD BsdfSample sample(
        vec3f wo, BsdfSampleInput u, TransportMode) const noexcept
    {
        if (wo.z == 0.0f) return {};

        const float cos_o = wo.z;
        wo.z = cuda_render_math::abs(cos_o);
        vec3f m;
        auto wi = detail::sample_ggx_reflection(distribution, wo, u.direction, m);
        // 可視法線を反射しても，方向が表面の裏に出る場合がある．再抽選はしない
        if (wi.z <= 0.0f) return {};

        const float area = distribution.projected_area(wo);
        const float probability = detail::ggx_reflection_pdf(distribution.d(m), area);
        // f cos_i / p = F G2 / G1(wo)．鋭いピークの D を相殺してから計算する
        const float ratio = 4.0f * wi.z * area * distribution.visibility(wo, wi);
        wi.z = cuda_render_math::copysign(wi.z, cos_o);
        return {wi, fresnel_schlick(dot(wo, m), f0) * ratio, probability,
            DirectionMeasure::solid_angle, ScatteringEvent::reflection};
    }
};
} // namespace renderer::bsdf
