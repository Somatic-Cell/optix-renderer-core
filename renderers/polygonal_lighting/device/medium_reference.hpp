#pragma once

#include "polygon.hpp"
#include "transmittance.hpp"
#include <renderer/polygonal_lighting/sampling_settings.hpp>
#include <cuda_sampling/random/pcg32.hpp>
#include <numbers>

namespace renderer::polygonal_lighting::detail
{
// wo は散乱点からカメラ，wi は散乱点から光源を向く．g > 0 は前方散乱．
[[nodiscard]] CUDA_RENDER_MATH_HD inline float phase_hg(float cos_theta, float g)
{
    const float c = ::fminf(1.0f, ::fmaxf(-1.0f, cos_theta));
    const float a = 1.0f - ::fabsf(g);
    const float d = a * a + 2.0f * (::fabsf(g) + g * c);
    return (0.25f * std::numbers::inv_pi_v<float>) * (1.0f - g * g) / (d * ::sqrtf(d));
}

// 各光源で距離 t と面積標本を独立に選ぶ．積分測度は dt dA．
// 一様距離の逆 PDF は extent，光源側の立体角への変換は |h| / r³．
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f medium_reference(
    const PolygonLights& lights, const MediumSettings& medium, const SamplingSettings& samples,
    std::uint64_t pixel, vec3f origin, vec3f direction, float extent)
{
    cuda_sampling::pcg32 rng(samples.seed, pixel ^ (std::uint64_t{1} << 62));
    vec3f result{};
    for (unsigned int i = 0; i < lights.count; ++i)
    {
        const auto& light = lights.lights[i];
        const auto* v = lights.vertices + light.first;
        vec3f sum{};
        for (unsigned int j = 0; j < samples.samples_per_light; ++j)
        {
            const float t = extent * rng.next_1d_open();
            const auto point = origin + t * direction;
            const float h = dot(light.normal, point - v[0].position);
            if (h == 0 || (h < 0 && !light.emission.two_sided)) continue;
            const auto sample = sample_polygon(light, v, {rng.next_1d(), rng.next_1d()});
            const auto delta = sample.point - point;
            const float r2 = dot(delta, delta);
            if (!(r2 > 0.0f)) continue;
            const float inv_r = cuda_render_math::rsqrt(r2);
            const float phase = phase_hg(dot(-direction, delta * inv_r), medium.g);
            const float weight = sample.inverse_pdf * (::fabsf(h) * inv_r) * (inv_r * inv_r);
            sum += transmittance(medium.sigma_t, t + ::sqrtf(r2)) * (weight * phase);
        }
        result += cwise_mul(light.emission.radiance, sum);
    }
    const auto sigma_s = cwise_mul(medium.sigma_t, medium.albedo);
    return cwise_mul(sigma_s, result) * (extent / static_cast<float>(samples.samples_per_light));
}
} // namespace renderer::polygonal_lighting::detail