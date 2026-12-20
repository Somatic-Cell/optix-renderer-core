#pragma once

#include <renderer/bsdf/ggx_reflection.hpp>
#include <renderer/bsdf/lambert.hpp>

namespace renderer::bsdf
{
// glTF 2.0 Appendix B の金属・誘電体混合を異方性 GGX に拡張する．
// 基底色は線形 RGB．金属度，基底色，接線・従法線方向の知覚的粗さは各成分 [0, 1]．
class MetallicRoughness
{
public:
    CUDA_RENDER_MATH_HD constexpr MetallicRoughness(
        vec3f base_color, float metallic, vec2f roughness) noexcept
        : ggx_(GgxDistribution::from_roughness(roughness)),
          f0_(metallic * base_color + (1.0f - metallic) * dielectric_f0),
          diffuse_{base_color * ((1.0f - metallic) * (1.0f - dielectric_f0))}
    {}

    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f eval(vec3f wo, vec3f wi, TransportMode mode) const noexcept
    {
        if (!detail::orient_reflection(wo, wi)) return {};
        const auto m = normalize(wo + wi);
        return eval_upper(wo, wi, dot(wo, m), ggx_.d(m), mode);
    }

    // 逆方向は wo と wi を入れ替え，ローブの選択確率も計算し直す．
    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wo, vec3f wi, TransportMode) const noexcept
    {
        if (!detail::orient_reflection(wo, wi)) return 0.0f;
        const auto m = normalize(wo + wi);
        return mixture_pdf(wo, wi, ggx_.d(m), specular_probability(wo.z));
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD BsdfSample sample(
        vec3f wo, BsdfSampleInput u, TransportMode mode) const noexcept
    {
        if (wo.z == 0.0f) return {};
        const float cos_o = wo.z;
        wo.z = cuda_render_math::abs(cos_o);
        const float p = specular_probability(wo.z);
        vec3f wi, m;
        if (u.component < p)
        {
            wi = detail::sample_ggx_reflection(ggx_, wo, u.direction, m);
            if (wi.z <= 0.0f) return {}; // 反対半球に出た標本は再抽選しない
        }
        else
        {
            wi = sampling::sample_cosine_hemisphere(u.direction);
            m = normalize(wo + wi);
        }

        // どちらを選んでも両ローブを評価する．法線と D は BRDF と PDF で共有する．
        const float d = ggx_.d(m);
        const float probability = mixture_pdf(wo, wi, d, p);
        const auto f = eval_upper(wo, wi, dot(wo, m), d, mode);
        const auto weight = f * (wi.z / probability);
        wi.z = cuda_render_math::copysign(wi.z, cos_o);
        return {wi, weight, probability,
            DirectionMeasure::solid_angle, ScatteringEvent::reflection};
    }

private:
    static constexpr float dielectric_f0 = 0.04f; // 屈折率 1.5
    GgxDistribution ggx_;
    vec3f f0_;
    Lambert diffuse_;

    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f eval_upper(
        vec3f wo, vec3f wi, float cos_m, float d, TransportMode mode) const noexcept
    {
        // Schlick は F0 に関してアフィン．光沢は混合後の F0，拡散は誘電体の透過分を使う．
        // 拡散側の (1 - metallic)(1 - 0.04) は構築時に反射率に含めてある．
        const float w = schlick_weight(cos_m);
        const auto f = f0_ + (1.0f - f0_) * w;
        return diffuse_.eval_cosines(wo.z, wi.z, mode) * (1.0f - w)
            + f * (d * ggx_.visibility(wo, wi));
    }

    // ローブ選択に限り，巨視的法線での Fresnel と拡散反射率の RGB 平均を重みとする．
    [[nodiscard]] CUDA_RENDER_MATH_HD float specular_probability(float cos_o) const noexcept
    {
        const auto rho = diffuse_.reflectance;
        const float diffuse = (rho.x + rho.y + rho.z) * (1.0f / 3.0f);
        if (diffuse == 0.0f) return 1.0f; // 黒い金属の垂直入射でも 0 / 0 を避ける
        const float specular = fresnel_schlick(cos_o, (f0_.x + f0_.y + f0_.z) * (1.0f / 3.0f));
        return specular / (specular + diffuse);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD float mixture_pdf(
        vec3f wo, vec3f wi, float d, float p) const noexcept
    {
        const float glossy = detail::ggx_reflection_pdf(d, ggx_.projected_area(wo));
        return p * glossy + (1.0f - p) * sampling::cosine_hemisphere_pdf(wi.z);
    }
};
} // namespace renderer::bsdf