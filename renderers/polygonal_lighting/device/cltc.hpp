#pragma once

#include "ltc.hpp"
#include <renderer/bsdf/eon.hpp>

namespace renderer::polygonal_lighting::detail
{
// Portsmouth et al. (2025), §4 の標本化 PDF を照明積分用の近似ローブに転用する．
// 原論文の推定器とは異なる．近似対象は余弦を含む f_EON |cos_i| で，
// 半球積分を EON の方向アルベドに合わせる．
template<bool include_uniform>
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f integrate_cltc(
    const PolygonLights& lights, vec3f point, vec3f side, vec3f ns, vec3f wo, const bsdf::Eon& eon)
{
    if (eon.roughness == 0.0f)
        return integrate_ltc<false>(lights, point, side, ns, wo, {eon.reflectance, {}, {}});

    const float mu = dot(ns, wo);
    const bsdf::Eon::Cltc m(mu, eon.roughness);
    // adj(M) を Y 成分が 1 になるように正の数でスケール．
    const float k = m.c / (m.a - m.b * m.d);
    const vec4f inverse{k, -k * m.d, -k * m.b, k * m.a};
    const auto energy = eon.directional_albedo(mu);
    float pu = 0.0f;
    if constexpr (include_uniform) pu = bsdf::Eon::uniform_fraction(mu, eon.roughness);
    constexpr auto base = include_uniform ? BaseLobe::uniform : BaseLobe::none;
    return integrate_ltc<true, false, base>(lights, point, side, ns, wo,
        {energy * pu, energy * ((1.0f - pu) / m.area_fraction), inverse});
}
} // namespace renderer::polygonal_lighting::detail