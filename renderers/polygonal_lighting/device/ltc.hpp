#pragma once

#include "transmittance.hpp"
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
        add_unit(direction * cuda_render_math::rsqrt(r2));
    }

    CUDA_RENDER_MATH_HD void add_unit(vec3f v)
    {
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

// 物理半球で切った多角形を北極と各辺の球面三角形に分け，Ω / (2π) を求める．
// CLTC と一様分布の混合で使う．逆変換後の半球で一様成分を切らない．
struct UniformIntegral
{
    vec3f first{}, last{};
    float sum{};
    bool started{};

    [[nodiscard]] CUDA_RENDER_MATH_HD static float half_angle(vec3f a, vec3f b)
    {
        return ::atan2f(cross(a, b).z, 1.0f + a.z + b.z + dot(a, b));
    }

    CUDA_RENDER_MATH_HD void add(vec3f direction)
    {
        const float r2 = dot(direction, direction);
        if (!(r2 > 0.0f)) return;
        const auto v = direction * cuda_render_math::rsqrt(r2);
        if (started) sum += half_angle(last, v);
        else first = v;
        last = v;
        started = true;
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD float value() const
    {
        if (!started) return 0.0f;
        return ::fminf(1.0f, ::fabsf(sum + half_angle(last, first)) * std::numbers::inv_pi_v<float>);
    }
};

enum class BaseLobe { cosine, uniform, none };

struct LtcLobes
{
    vec3f base_weight;
    vec3f transformed_weight;
    vec4f inverse; // selfshadow/ltc_code の ltc_1.dds，列優先の XZ 部分
};

// MC と同じ幾何法線・シェーディング法線の半球で制限し，変換ローブには
// 逆変換後の clamped cosine の支持域も適用する．光源の片面判定は積分前に行う．
template<bool transformed_lobe, bool medium = false, BaseLobe base = BaseLobe::cosine>
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f integrate_ltc(
    const PolygonLights& lights, vec3f point, vec3f side, vec3f ns, vec3f wo, const LtcLobes& lobes, vec3f sigma_t = {})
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

        // 媒質があるときだけ，光源側の透過率を三角形ごとに掛ける．
        const unsigned int pieces = medium ? light.count - 2 : 1;
        for (unsigned int k = 0; k < pieces; ++k)
        {
            HemisphereClip geometry, shading, transformed;
            CosineIntegral diffuse, specular;
            UniformIntegral uniform;
            auto spec_edge = [&](vec3f p) { specular.add(p); };
            auto surface_edge = [&](vec3f p)
            {
                if constexpr (base == BaseLobe::cosine) diffuse.add(p);
                if constexpr (base == BaseLobe::uniform) uniform.add(p);
                if constexpr (transformed_lobe)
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
            auto le = light.emission.radiance;
            if constexpr (medium)
            {
                const auto a = v[0].position - point;
                const auto b = v[k + 1].position - point;
                const auto c = v[k + 2].position - point;
                le = cwise_mul(le, kt_transmittance(sigma_t, a, b, c));
                geometry.add(a, dot(side, a), geometry_edge);
                geometry.add(b, dot(side, b), geometry_edge);
                geometry.add(c, dot(side, c), geometry_edge);
            }
            else
            {
                for (unsigned int j = 0; j < light.count; ++j)
                {
                    const auto p = v[j].position - point;
                    geometry.add(p, dot(side, p), geometry_edge);
                }
            }
            geometry.close(geometry_edge);
            shading.close(surface_edge);
            vec3f value{};
            if constexpr (base == BaseLobe::cosine) value = lobes.base_weight * diffuse.value();
            if constexpr (base == BaseLobe::uniform) value = lobes.base_weight * uniform.value();
            if constexpr (transformed_lobe)
            {
                transformed.close(spec_edge);
                value += lobes.transformed_weight * specular.value();
            }
            result += cwise_mul(le, value);
        }
    }
    return result;
}
} // namespace renderer::polygonal_lighting::detail