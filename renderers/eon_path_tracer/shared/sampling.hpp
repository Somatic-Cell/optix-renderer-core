#pragma once

#include <renderer/bsdf/eon.hpp>
#include <renderer/emitter/rectangle.hpp>

namespace renderer::eon_path_tracer
{
using cuda_render_math::vec2f;
using cuda_render_math::vec3f;
using bsdf::TransportMode;

enum class Sampler : unsigned { cosine, cltc_uniform };
enum class Integrator : unsigned { pt, nee_mis };

// 両手法の評価対象は常に元の EON．方向，立体角 PDF，f cos / PDF をセットで扱う．
struct Proposal
{
    Sampler sampler;
    bsdf::Eon eon;
    vec3f wo;

    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wi) const
    {
        return sampler == Sampler::cosine ? sampling::cosine_hemisphere_pdf(wi.z)
            : eon.pdf(wo, wi, TransportMode::radiance);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD bsdf::BsdfSample sample(vec2f u) const
    {
        if (sampler == Sampler::cltc_uniform)
            return eon.sample_2d(wo, u, TransportMode::radiance);

        const auto wi = sampling::sample_cosine_hemisphere(u);
        const float p = sampling::cosine_hemisphere_pdf(wi.z);
        if (!(p > 0.0f)) return {};
        const auto weight = eon.roughness == 0.0f ? eon.reflectance
            : eon.eval(wo, wi, TransportMode::radiance) * (wi.z / p);
        return {wi, weight, p};
    }
};

// 各手法 1 標本，β = 2．入力は同じ頂点からの立体角密度．
[[nodiscard]] CUDA_RENDER_MATH_HD inline float mis_weight(float selected, float other)
{
    if (!(selected > 0.0f)) return 0.0f;
    const float r = other / selected;
    return 1.0f / (1.0f + r * r);
}

[[nodiscard]] CUDA_RENDER_MATH_HD inline float light_pdf(
    const emitter::Rectangle& light, vec3f wi, float distance_squared)
{
    const float cosine = -dot(wi, light.normal);
    return cosine > 0.0f ? distance_squared / (light.area * cosine) : 0.0f;
}

// 非発光の裏面も不透明．wi は単位方向．
[[nodiscard]] CUDA_RENDER_MATH_HD inline float light_distance(
    const emitter::Rectangle& light, vec3f origin, vec3f wi)
{
    const float d = dot(wi, light.normal);
    if (d == 0.0f) return 0.0f;
    const float t = dot(light.center - origin, light.normal) / d;
    if (!(t > 0.0f)) return 0.0f;
    const auto q = (origin - light.center) + t * wi;
    return cuda_render_math::abs(dot(q, light.half_u)) <= dot(light.half_u, light.half_u)
        && cuda_render_math::abs(dot(q, light.half_v)) <= dot(light.half_v, light.half_v)
        ? t : 0.0f;
}
} // namespace renderer::eon_path_tracer
