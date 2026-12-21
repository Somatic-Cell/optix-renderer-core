#pragma once

#include <renderer/polygonal_lighting/polygon_lights.hpp>
#include <cuda_render_math/orthonormal_basis.hpp>

#include <cmath>
#include <numbers>

namespace renderer::polygonal_lighting::detail
{
using cuda_render_math::vec3f;
using cuda_render_math::vec4f;

// Heitz et al. (2016), Real-Time Polygonal-Light Shading with Linearly Transformed Cosines.
// 単位球面上の辺の積分．正規化した clamped cosine なので最後に 2π で割る．
struct CosineIntegral
{
    vec3f first{}, last{};
    float sum{};
    bool started{};

    [[nodiscard]] CUDA_RENDER_MATH_HD static float edge(vec3f a, vec3f b)
    {
        const auto c = cross(a, b);
        const float s = ::sqrtf(dot(c, c));
        return s > 0.0f ? (c.z / s) * ::atan2f(s, dot(a, b)) : 0.0f;
    }

    CUDA_RENDER_MATH_HD void add(vec3f direction)
    {
        const float r2 = dot(direction, direction);
        if (!(r2 > 0.0f)) return;
        const auto v = direction * cuda_render_math::rsqrt(r2);
        if (started) sum += edge(last, v);
        else first = v;
        last = v;
        started = true;
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD float value() const
    {
        if (!started) return 0.0f;
        const float integral = ::fabsf(sum + edge(last, first)) * (0.5f * std::numbers::inv_pi_v<float>);
        return ::fminf(1.0f, integral);
    }
};

// 原点を通る半空間で逐次クリップする．配列をスレッドごとに持たず，
// 最終辺を閉じるために必要な始点と直前の点だけを残す．
struct HemisphereClip
{
    vec3f first{}, last{};
    float first_d{}, last_d{};
    bool started{};

    template<class Emit>
    CUDA_RENDER_MATH_HD void cross_plane(vec3f v, float d, Emit& emit) const
    {
        if ((last_d < 0 && d > 0) || (last_d > 0 && d < 0))
            emit((last * ::fabsf(d) + v * ::fabsf(last_d)) / ::fabsf(d - last_d));
    }

    template<class Emit>
    CUDA_RENDER_MATH_HD void add(vec3f v, float d, Emit& emit)
    {
        if (started) cross_plane(v, d, emit);
        else
        {
            first = v;
            first_d = d;
            started = true;
        }
        if (d >= 0) emit(v);
        last = v;
        last_d = d;
    }

    template<class Emit>
    CUDA_RENDER_MATH_HD void close(Emit& emit) const
    {
        if (started) cross_plane(first, first_d, emit);
    }
};

struct LtcLobes
{
    vec3f diffuse;
    vec3f specular;
    vec4f inverse; // selfshadow/ltc_code の ltc_1.dds，列優先の XZ 部分
};

// MC と同じ幾何法線・シェーディング法線の半球で制限し，光沢ローブには
// 逆変換後の clamped cosine の支持域も適用する．光源の片面判定は積分前に行う．
template<bool glossy>
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f integrate_ltc(
    const PolygonLights& lights, vec3f point, vec3f side, vec3f ns, vec3f wo, const LtcLobes& lobes)
{
    const float cos_o = dot(ns, wo);
    if (cos_o == 0.0f) return {};
    const auto n = cos_o < 0 ? -ns : ns;
    const auto projected = wo - ns * cos_o;
    const float len2 = dot(projected, projected);
    const auto x = len2 > 1.0e-12f ? projected * cuda_render_math::rsqrt(len2)
                                    : cuda_render_math::basis_from_unit_normal(n).x;
    const auto y = cross(n, x);
    vec3f result{};
    for (unsigned int i = 0; i < lights.count; ++i)
    {
        const auto& light = lights.lights[i];
        const auto* v = lights.vertices + light.first;
        const float h = dot(light.normal, point - v[0].position);
        if (h == 0 || (h < 0 && !light.emission.two_sided)) continue;

        HemisphereClip geometry, shading, transformed;
        CosineIntegral diffuse, specular;
        auto spec_edge = [&](vec3f p) { specular.add(p); };
        auto surface_edge = [&](vec3f p)
        {
            diffuse.add(p);
            if constexpr (glossy)
            {
                const auto m = lobes.inverse;
                const vec3f q{m.x*p.x + m.z*p.z, p.y, m.y*p.x + m.w*p.z};
                transformed.add(q, q.z, spec_edge);
            }
        };
        auto geometry_edge = [&](vec3f p)
        {
            const vec3f local{dot(x, p), dot(y, p), dot(n, p)};
            shading.add(local, local.z, surface_edge);
        };
        for (unsigned int j = 0; j < light.count; ++j)
        {
            const auto p = v[j].position - point;
            geometry.add(p, dot(side, p), geometry_edge);
        }
        geometry.close(geometry_edge);
        shading.close(surface_edge);
        vec3f value = lobes.diffuse * diffuse.value();
        if constexpr (glossy)
        {
            transformed.close(spec_edge);
            value += lobes.specular * specular.value();
        }
        result += cwise_mul(light.emission.radiance, value);
    }
    return result;
}
} // namespace renderer::polygonal_lighting::detail