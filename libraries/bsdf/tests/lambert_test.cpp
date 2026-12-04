#include <renderer/bsdf/lambert.hpp>
#include <cuda_render_math/vector_geometry.hpp>

#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

int main()
try
{
    using namespace renderer::bsdf;
    using cuda_render_math::vec3f;
    const Lambert material{{0.2f, 0.5f, 0.9f}};
    const auto rho = material.reflectance;

    for (const float side : {1.0f, -1.0f})
    {
        const vec3f wo{0.0f, 0.0f, side};
        const vec3f wi{0.8f, 0.0f, side * 0.6f};
        const auto mode = TransportMode::radiance;
        const float inv_pi = 1.0f / std::numbers::pi_v<float>;
        if (length(material.eval(wo, wi, mode) - rho * inv_pi) > 1.0e-6f
            || std::abs(material.pdf(wo, wi, mode) - 0.6f * inv_pi) > 1.0e-6f
            || std::abs(material.pdf(wi, wo, mode) - inv_pi) > 1.0e-6f)
            throw std::runtime_error("Lambert BRDF or forward/reverse PDF");

        if (length(material.eval(wo, -wi, mode)) != 0.0f || material.pdf(wo, -wi, mode) != 0.0f)
            throw std::runtime_error("Lambert must not transmit");

        // u.x = 1/4, u.y = 1/4 は円板上の (0, 1/2) に写る．
        for (const auto transport : {TransportMode::radiance, TransportMode::importance})
        {
            const auto s = material.sample(wo, {0.5f, {0.25f, 0.25f}}, transport);
            const vec3f expected{0.0f, 0.5f, side * std::sqrt(0.75f)};
            if (length(s.wi - expected) > 1.0e-6f || s.probability <= 0.0f
                || s.event != ScatteringEvent::reflection || s.measure != DirectionMeasure::solid_angle)
                throw std::runtime_error("Cosine-weighted hemisphere sample");

            const auto f = material.eval(wo, s.wi, transport);
            if (s.probability != material.pdf(wo, s.wi, transport)
                || length(s.weight - f * (std::abs(s.wi.z) / s.probability)) > 1.0e-6f)
                throw std::runtime_error("Sample weight or PDF is inconsistent");
        }
    }
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << "Lambert test failed: " << error.what() << '\n';
    return 1;
}
