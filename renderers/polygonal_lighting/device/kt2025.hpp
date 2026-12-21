#pragma once

#include "ltc.hpp"
#include <renderer/polygonal_lighting/kt_lut.hpp>
#include <renderer/polygonal_lighting/medium_settings.hpp>

#include <cfloat>

namespace renderer::polygonal_lighting::detail
{
// KT, Shah & Narayanan, Eurographics 2025, VolumeLTC.
// フィットには微小な非対角成分もあるので，著者実装と同じ接線方向を使う．
[[nodiscard]] CUDA_RENDER_MATH_HD inline cuda_render_math::orthonormal_basis3f kt_frame(vec3f wo)
{
    if (wo.z < -0.999999f) return {{0, -1, 0}, {-1, 0, 0}, wo};
    const float a = 1.0f / (1.0f + wo.z);
    const float b = -wo.x * wo.y * a;
    return {normalize(vec3f{1.0f - wo.x * wo.x * a, b, -wo.x}),
            normalize(vec3f{b, 1.0f - wo.y * wo.y * a, -wo.y}), wo};
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f kt_transform(const KtLobe& lobe, vec3f v)
{
    return {dot(lobe.rows[0], v), dot(lobe.rows[1], v), dot(lobe.rows[2], v)};
}

// 逆変換後の三角形を z >= 0 でクリップする．逆余弦ローブ (1-z)/π では
// 同じ球面多角形の Ω/π から余弦積分を引く．Ω は符号付き三角形の和で計算する．
template<bool complement>
[[nodiscard]] CUDA_RENDER_MATH_HD inline float kt_lobe(
    const KtLobe& lobe, vec3f a, vec3f b, vec3f c)
{
    HemisphereClip clip;
    CosineIntegral cosine;
    float half_omega = 0;
    unsigned int count = 0;
    auto emit = [&](vec3f p)
    {
        const float r2 = dot(p, p);
        if (!(r2 > 0.0f)) return;
        const vec3f v = p * cuda_render_math::rsqrt(r2);
        if constexpr (complement)
        {
            if (count >= 2)
            {
                const auto first = cosine.first;
                const auto prev = cosine.last;
                const float det = dot(first, cross(prev - first, v - first));
                const float denom = 1.0f + dot(first, prev) + dot(prev, v) + dot(v, first);
                half_omega += ::atan2f(det, denom);
            }
        }
        cosine.add_unit(v);
        ++count;
    };
    const auto x = kt_transform(lobe, a);
    const auto y = kt_transform(lobe, b);
    const auto z = kt_transform(lobe, c);
    clip.add(x, x.z, emit);
    clip.add(y, y.z, emit);
    clip.add(z, z.z, emit);
    clip.close(emit);
    if (count < 3) return 0.0f;
    const float e = cosine.value();
    if constexpr (complement)
        return lobe.amplitude * ::fmaxf(0.0f, 2.0f * std::numbers::inv_pi_v<float> * ::fabsf(half_omega) - e);
    return lobe.amplitude * e;
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline float kt_phase_integral(
    const KtFit& fit, float g, vec3f a, vec3f b, vec3f c)
{
    // g = 0 も含め，基底の選択は VolumeLTC の evaluateHGLTU に合わせる．
    if (g < 0.0f)
        return kt_lobe<false>(fit.upper, a, b, c) + kt_lobe<true>(fit.lower, a, b, c);
    return kt_lobe<true>(fit.upper, a, b, c) + kt_lobe<false>(fit.lower, a, b, c);
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f kt_incident(
    const PolygonLights& lights, const MediumSettings& medium, const KtFit& fit,
    const cuda_render_math::orthonormal_basis3f& frame, vec3f point)
{
    vec3f result{};
    for (unsigned int i = 0; i < lights.count; ++i)
    {
        const auto& light = lights.lights[i];
        const auto* v = lights.vertices + light.first;
        const auto a = v[0].position - point;
        const float h = -dot(light.normal, a);
        if (h == 0 || (h < 0 && !light.emission.two_sided)) continue;
        const auto local_a = to_local(frame, a);
        auto b = v[1].position - point;
        auto local_b = to_local(frame, b);
        vec3f sum{};
        for (unsigned int j = 2; j < light.count; ++j)
        {
            const auto c = v[j].position - point;
            const auto local_c = to_local(frame, c);
            const float e = kt_phase_integral(fit, medium.g, local_a, local_b, local_c);
            sum += kt_transmittance(medium.sigma_t, a, b, c) * e;
            b = c;
            local_b = local_c;
        }
        result += cwise_mul(light.emission.radiance, sum);
    }
    return result;
}

// 補足資料 Algorithm 1 は N 区間の台形則，公開 integrateDLVol は N 点の左端則．
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f kt_airlight(
    const PolygonLights& lights, const MediumSettings& medium, const KtFit& fit,
    vec3f origin, vec3f direction, float extent, bool ends_on_light)
{
    const auto frame = kt_frame(-direction);
    const auto n = medium.quadrature_intervals;
    const float step = extent / static_cast<float>(n);
    const bool trapezoid = medium.quadrature == Quadrature::trapezoid;
    vec3f sum{};
    for (unsigned int i = 0; i < n; ++i)
    {
        const float t = step * static_cast<float>(i);
        const auto incident = kt_incident(lights, medium, fit, frame, origin + direction * t);
        const float weight = trapezoid && i == 0 ? 0.5f : 1.0f;
        sum += cwise_mul(transmittance(medium.sigma_t, t), incident) * weight;
    }
    if (trapezoid)
    {
        // 発光面と同一平面では方向の投影が特異になるため，光源上の端点だけカメラ側から評価する．
        const float t = ends_on_light ? extent * (1.0f - 16.0f * FLT_EPSILON) : extent;
        const auto incident = kt_incident(lights, medium, fit, frame, origin + direction * t);
        sum += cwise_mul(transmittance(medium.sigma_t, extent), incident) * 0.5f;
    }
    return cwise_mul(cwise_mul(medium.sigma_t, medium.albedo), sum) * step;
}
} // namespace renderer::polygonal_lighting::detail