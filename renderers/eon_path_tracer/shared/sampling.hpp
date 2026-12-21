#pragma once

#include "eon_atc5.h"
#include <renderer/bsdf/eon.hpp>
#include <renderer/emitter/rectangle.hpp>

namespace renderer::eon_path_tracer
{
using cuda_render_math::vec2f;
using cuda_render_math::vec3f;
using bsdf::TransportMode;

enum class Integrator : unsigned { pt, nee_mis };

// ワールド +Y が天頂．両極に同じ値を指定すると一様な環境光になる．
struct Environment
{
    vec3f zenith, nadir;

    [[nodiscard]] CUDA_RENDER_MATH_HD vec3f radiance(vec3f wi) const noexcept
    {
        return nadir + (zenith - nadir) * (0.5f * (1.0f + wi.y));
    }
};

// どの提案分布も，同じ局所座標と EON の評価値を使う．
struct Surface
{
    bsdf::Eon eon;
    vec3f wo;

    [[nodiscard]] CUDA_RENDER_MATH_HD bsdf::BsdfSample weighted(vec3f wi, float p) const
    {
        if (!(p > 0.0f && wi.z > 0.0f)) return {};
        return {wi, eon.eval(wo, wi, TransportMode::radiance) * (wi.z / p), p};
    }
};

struct CosineProposal
{
    Surface surface;

    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wi) const
    {
        return sampling::cosine_hemisphere_pdf(wi.z);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD bsdf::BsdfSample sample(vec2f u) const
    {
        const auto wi = sampling::sample_cosine_hemisphere(u);
        const float p = pdf(wi);
        if (surface.eon.roughness == 0.0f && p > 0.0f) return {wi, surface.eon.reflectance, p};
        return surface.weighted(wi, p);
    }
};

struct CltcUniformProposal
{
    Surface surface;
    bsdf::Eon::Proposal prepared{surface.wo, surface.eon.roughness};

    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wi) const
    {
        return prepared.pdf(wi);
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD bsdf::BsdfSample sample(vec2f u) const
    {
        const auto s = prepared.sample_2d(u);
        if (surface.eon.roughness == 0.0f && s.probability > 0.0f)
            return {s.wi, surface.eon.reflectance, s.probability};
        return surface.weighted(s.wi, s.probability);
    }
};

struct Atc5Proposal
{
    Surface surface;
    // prepare と方位角変換は提供ヘッダに任せ，係数はこの頂点の NEE と経路継続で共有する．
    eon_atc5::Proposal prepared = eon_atc5::prepare(surface.eon.roughness,
        {surface.wo.x, surface.wo.y, surface.wo.z});

    [[nodiscard]] CUDA_RENDER_MATH_HD float pdf(vec3f wi) const
    {
        return eon_atc5::pdf(prepared, {wi.x, wi.y, wi.z});
    }

    [[nodiscard]] CUDA_RENDER_MATH_HD bsdf::BsdfSample sample(vec2f u) const
    {
        const auto s = eon_atc5::sample(prepared, u.x, u.y);
        return surface.weighted({s.wi.x, s.wi.y, s.wi.z}, s.pdf);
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
