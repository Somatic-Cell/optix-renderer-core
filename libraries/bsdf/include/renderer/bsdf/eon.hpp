#pragma once

#include <renderer/bsdf/bsdf_sample.hpp>
#include <renderer/sampling/geometry.hpp>
#include <cuda_render_math/scalar_math.hpp>
#include <cuda_render_math/vector_geometry.hpp>

#include <cmath>
#include <numbers>

namespace renderer::bsdf
{
using cuda_render_math::vec2f;
using cuda_render_math::vec3f;

// Portsmouth, Kutz and Hill, "EON: A Practical Energy-Preserving Rough Diffuse BRDF"
// JCGT 14(1), 2025. https://arxiv.org/abs/2410.18026
// 局所座標の wo, wi は面から外向き．両面とも同じ BRDF で，透過しない．
struct Eon
{
    vec3f reflectance; // 単散乱アルベド ρ，線形 RGB，各成分 [0, 1]
    float roughness;   // EON の r ∈ [0, 1]．角度や GGX の α には変換しない

    // 反射半球上で f_EON(wo, wi) |cos_i| を積分した値．白色では方向によらず 1．
    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f directional_albedo(float cos_o) const noexcept
    {
        if (roughness == 0.0f) return reflectance;
        const float b = roughness / (1.0f + c1 * roughness);
        const float missing = b * deficit(cuda_render_math::abs(cos_o));
        return reflectance + (multiple_albedo(b) - reflectance) * missing;
    }

    // Listing 2, 3 の順変換 M = [(a,0,b), (0,c,0), (d,0,1)]（行表記）．
    // 標本生成，PDF 評価，外部での積分に同じ係数を使う．
    struct Cltc
    {
        float a, b, c, d, area_fraction;

        CUDA_RENDER_MATH_HD Cltc(float cos_o, float r) noexcept
        {
            const float m = cuda_render_math::saturate(cuda_render_math::abs(cos_o));
            a = 1.0f + r * (0.303392f + m * (0.111709f * m - 0.518982f)
                + r * (0.335918f * m - 0.276266f));
            b = r * (1.16407f - 1.15859f * m + r * (0.150105f * m - 0.150815f))
                / (1.43545f - m * m * m);
            c = 1.0f + r * (0.20013f + m * (0.261777f * m - 0.506373f));
            d = r * (0.540852f + m * (0.475392f * m - 1.01625f))
                / (m * (m + 0.0725628f) - 1.0743f);
            area_fraction = 0.5f * (1.0f + cuda_render_math::rsqrt(1.0f + d * d));
        }
    };

    [[nodiscard]] CUDA_RENDER_MATH_HD static float uniform_fraction(float cos_o, float r) noexcept
    {
        const float m = cuda_render_math::saturate(cuda_render_math::abs(cos_o));
        return ::powf(r, 0.1f) * (0.162925f
            + m * (-0.372058f + m * (0.538233f - 0.290822f * m)));
    }

    // 同じ交点で複数の光源標本を評価する場合，出射方向の方向アルベドと
    // 多重散乱の色補正を一度だけ求める．s は接平面への射影どうしの内積．
    struct View
    {
        float cos_o, r;
        vec3f single, multiple;

        [[nodiscard]] CUDA_RENDER_MATH_HD vec3f eval(float cos_i, float s) const noexcept
        {
            if (!same_hemisphere(cos_o, cos_i)) return {};
            if (r == 0.0f) return single;
            const float mu_i = cuda_render_math::abs(cos_i);
            const float t = s > 0.0f ? (cuda_render_math::max)(cuda_render_math::abs(cos_o), mu_i) : 1.0f;
            return single * (1.0f + r * (s / t)) + multiple * deficit(mu_i);
        }
    };

    [[nodiscard]] CUDA_RENDER_MATH_HD View prepare(float cos_o) const noexcept
    {
        if (roughness == 0.0f) return {cos_o, 0.0f, reflectance * inv_pi, {}};
        const float a = 1.0f / (1.0f + c1 * roughness);
        const float b = a * roughness;

        // 1 - E_F(μ) = B D(μ)，1 - avg(E_F) = B (c1 - c2)．
        // 多重散乱項の B を約分し，微小な r で 1 - avg(E_F) が丸めで消えるのを防ぐ．
        const auto rho_ms = multiple_albedo(b);
        const float multiple = b * deficit(cuda_render_math::abs(cos_o)) / (c1 - c2);
        return {cos_o, roughness, reflectance * (a * inv_pi), rho_ms * (multiple * inv_pi)};
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f eval(vec3f wo, vec3f wi, TransportMode) const noexcept
    {
        return prepare(wo.z).eval(wi.z, wo.x * wi.x + wo.y * wi.y);
    }

    // 同じ出射方向で光源標本の PDF と経路継続の両方を計算するときに共有する．
    // 提案分布は反射率に依存しない．方向は wo と同じ局所座標，密度は立体角測度．
    struct Proposal : private Cltc
    {
        struct DirectionSample
        {
            vec3f wi;
            float probability;
        };

        CUDA_RENDER_MATH_HD Proposal(vec3f wo, float r) noexcept
            : Cltc(wo.z, r), cos_o(wo.z), pu(r == 0.0f ? 0.0f : uniform_fraction(wo.z, r))
        {
            const float l2 = wo.x * wo.x + wo.y * wo.y;
            axis = l2 > 0.0f ? vec2f{wo.x, wo.y} * cuda_render_math::rsqrt(l2) : vec2f{1.0f, 0.0f};
            // 変換前 cosine のクリップによる条件付けとローブ選択確率を含める．
            uniform_term = pu * (0.5f * inv_pi);
            cltc_factor = (1.0f - pu) * inv_pi / area_fraction;
        }

        [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wi) const noexcept
        {
            if (!same_hemisphere(cos_o, wi.z)) return 0.0f;
            wi.z = cuda_render_math::abs(wi.z);
            if (pu == 0.0f) return sampling::cosine_hemisphere_pdf(wi.z);
            return positive_pdf(wi);
        }

        // Listing 4．第 1 乱数を選択したローブの区間で再写像する．
        [[nodiscard]] CUDA_RENDER_MATH_HD DirectionSample sample_2d(vec2f u) const noexcept
        {
            // 半球一様サンプラは z = 1 - x を使う．pu=0 では再写像は恒等．
            const float x = u.x < pu ? 1.0f - u.x / pu : (u.x - pu) / (1.0f - pu);
            return sample({u.x, {(cuda_render_math::min)(x, 0x1.fffffep-1f), u.y}});
        }

        [[nodiscard]] CUDA_RENDER_MATH_HD DirectionSample sample(BsdfSampleInput u) const noexcept
        {
            if (cos_o == 0.0f) return {};
            // 一様半球の投影半径² = 1 - (1 - x)²．warp 内で選ぶローブが
            // 異なっても sqrt と方位角の sincos は一度で済む．
            const bool uniform = u.component < pu;
            const float x = u.direction.x;
            const auto disk = sampling::sample_uniform_disk_polar(
                {uniform ? x * (2.0f - x) : x, u.direction.y});
            DirectionSample result;
            if (pu == 0.0f)
            {
                const vec3f wi{disk, cuda_render_math::sqrt(1.0f - x)};
                result = {wi, sampling::cosine_hemisphere_pdf(wi.z)};
            }
            else if (uniform)
            {
                const vec3f wi{disk, 1.0f - x};
                result = {wi, positive_pdf(wi)};
            }
            else result = sample_cltc(disk);

            if (result.wi.z <= 0.0f) return {};
            result.wi.z = cuda_render_math::copysign(result.wi.z, cos_o);
            return result;
        }

    private:
        float cos_o, pu, uniform_term, cltc_factor;
        vec2f axis;

        // NEE と一様ローブで使用する逆変換．h = adj(M) wi．
        [[nodiscard]] CUDA_RENDER_MATH_HD float positive_pdf(vec3f wi) const noexcept
        {
            const float x = axis.x * wi.x + axis.y * wi.y;
            const float y = axis.x * wi.y - axis.y * wi.x;
            const float minor_xz = a - b * d;
            const vec3f h{c * (x - b * wi.z), minor_xz * y, c * (a * wi.z - d * x)};
            const float scale = c * minor_xz / dot(h, h);
            return uniform_term + cltc_factor * (cuda_render_math::max)(0.0f, h.z) * scale * scale;
        }

        [[nodiscard]] CUDA_RENDER_MATH_HD DirectionSample sample_cltc(vec2f disk) const noexcept
        {
            // クリップで残る水平断面に円板を写す．d の符号で切り詰める側が決まる．
            const float edge = cuda_render_math::sqrt(1.0f - disk.y * disk.y);
            const float x = cuda_render_math::copysign(edge * (1.0f - area_fraction), d)
                - area_fraction * disk.x;
            const float z = cuda_render_math::sqrt((cuda_render_math::max)(0.0f,
                1.0f - disk.y * disk.y - x * x));
            const float tx = a * x + b * z;
            const float ty = c * disk.y;
            const vec3f t{axis.x * tx - axis.y * ty, axis.y * tx + axis.x * ty, d * x + z};
            const float l2 = dot(t, t);
            const float il = cuda_render_math::rsqrt(l2);
            // 順変換の立体角ヤコビアンは det(M) / |t|³．正規化前の長さと基底の z を再利用する．
            const float det = c * (a - b * d);
            const float p = uniform_term + cltc_factor * z * l2 * (l2 * il) / det;
            return {t * il, p};
        }
    };

    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wo, vec3f wi, TransportMode) const noexcept
    {
        if (!same_hemisphere(wo.z, wi.z)) return 0.0f;
        if (roughness == 0.0f) return sampling::cosine_hemisphere_pdf(cuda_render_math::abs(wi.z));
        return Proposal{wo, roughness}.pdf(wi);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD BsdfSample sample_2d(
        vec3f wo, vec2f u, TransportMode mode) const noexcept
    {
        if (roughness == 0.0f) return sample(wo, {0.0f, u}, mode);
        return weighted(wo, Proposal{wo, roughness}.sample_2d(u), mode);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD BsdfSample sample(
        vec3f wo, BsdfSampleInput u, TransportMode mode) const noexcept
    {
        if (wo.z == 0.0f) return {};
        if (roughness == 0.0f)
        {
            auto wi = sampling::sample_cosine_hemisphere(u.direction);
            const float p = sampling::cosine_hemisphere_pdf(wi.z);
            wi.z = cuda_render_math::copysign(wi.z, wo.z);
            return {wi, reflectance, p};
        }
        return weighted(wo, Proposal{wo, roughness}.sample(u), mode);
    }

private:
    static constexpr float inv_pi = std::numbers::inv_pi_v<float>;
    static constexpr float c1 = 0.5f - (2.0f / 3.0f) * inv_pi;
    static constexpr float c2 = 2.0f / 3.0f - (28.0f / 15.0f) * inv_pi;

    [[nodiscard]] CUDA_RENDER_MATH_HD static bool same_hemisphere(float a, float b) noexcept
    {
        return (a > 0.0f && b > 0.0f) || (a < 0.0f && b < 0.0f);
    }

    // Listing 1 の解析式．(1 - sin³θ) / μ を有理化し，掠れ角での除算を取り除く．
    [[nodiscard]] CUDA_RENDER_MATH_HD static float deficit(float mu) noexcept
    {
        mu = cuda_render_math::saturate(mu);
        const float s = cuda_render_math::sqrt(1.0f - mu * mu);
        const float g = s * (::acosf(mu) - 2.0f / 3.0f + (mu / 3.0f) * (2.0f / (1.0f + s) - s));
        return (cuda_render_math::max)(0.0f, c1 - inv_pi * g);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f multiple_albedo(float b) const noexcept
    {
        const float loss = b * (c1 - c2);
        return cwise_div(cwise_mul(reflectance, reflectance) * (1.0f - loss), 1.0f - reflectance * loss);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD BsdfSample weighted(
        vec3f wo, Proposal::DirectionSample s, TransportMode mode) const noexcept
    {
        if (!(s.probability > 0.0f)) return {};
        const float weight = cuda_render_math::abs(s.wi.z) / s.probability;
        return {s.wi, eval(wo, s.wi, mode) * weight, s.probability};
    }
};
} // namespace renderer::bsdf
