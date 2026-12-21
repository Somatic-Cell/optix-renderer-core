#include <renderer/bsdf/eon.hpp>
#include <renderer/bsdf/lambert.hpp>

#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace renderer::bsdf;
constexpr auto mode = TransportMode::radiance;

void check_eval()
{
    constexpr vec3f wo{0.8f, 0.0f, 0.6f};
    constexpr vec3f wi{0.6f, 0.0f, 0.8f};
    constexpr vec3f opposite{-0.6f, 0.0f, 0.8f};
    const Eon eon{{0.2f, 0.6f, 1.0f}, 0.8f};
    // Listing 1 の解析式を倍精度で評価した参照値．s/t の両方の分岐を通る．
    const vec3f forward{0.07839920f, 0.24706937f, 0.43414559f};
    const vec3f backward{0.03368908f, 0.11293900f, 0.21059497f};
    if (!(length(eon.eval(wo, wi, mode) - forward) < 1.0e-6f
        && length(eon.eval(wo, opposite, mode) - backward) < 1.0e-6f
        && length(eon.eval(-wi, -wo, TransportMode::importance) - forward) < 1.0e-6f))
        throw std::runtime_error("EON single and multiple scattering or reciprocity");

    const Eon smooth{eon.reflectance, 0.0f};
    const Lambert lambert{eon.reflectance};
    if (length(smooth.eval(wo, wi, mode) - lambert.eval(wo, wi, mode)) != 0.0f
        || smooth.pdf(wo, wi, mode) != lambert.pdf(wo, wi, mode))
        throw std::runtime_error("EON Lambert limit");

    if (length(eon.eval(wo, -wi, mode)) != 0.0f || eon.pdf(wo, -wi, mode) != 0.0f
        || eon.sample({1.0f, 0.0f, 0.0f}, {}, mode).probability != 0.0f)
        throw std::runtime_error("EON reflection hemisphere");

    const vec3f grazing{1.0f, 0.0f, 1.0e-8f};
    const float value = eon.eval(grazing, wi, mode).x;
    if (!(value > 0.0f && std::isfinite(value))) throw std::runtime_error("EON grazing angle");
}

void check_mixture()
{
    // 第 1 乱数が選択境界にある場合も，順変換で求めた密度を独立な逆変換と照合する．
    for (const float mu : {0.995f, 0.4f, -0.4f, 0.001f})
    {
        const float s = std::sqrt(1.0f - mu * mu);
        const vec3f wo{0.6f * s, -0.8f * s, mu};
        const Eon::Proposal q{wo, 1.0f};
        const float pu = Eon::uniform_fraction(mu, 1.0f);
        for (const float x : {0.5f * pu, pu, 0.5f * (pu + 1.0f)})
        {
            const auto a = q.sample_2d({x, 0.37f});
            if (!(a.wi.z * mu > 0.0f && a.probability > 0.0f
                && std::abs(a.probability - q.pdf(a.wi)) < 1.0e-6f))
                throw std::runtime_error("EON 2D mixture PDF");
        }
    }
}

void check_integrals(vec3f wo, float roughness)
{
    const Eon white{{1.0f, 1.0f, 1.0f}, roughness};
    double energy = 0.0, mass = 0.0, first = 0.0;
    constexpr int n = 128;
    for (int j = 0; j < 2 * n; ++j)
        for (int i = 0; i < n; ++i)
        {
            const vec2f u{(i + 0.5f) / n, (j + 0.5f) / (2 * n)};
            auto wi = renderer::sampling::sample_uniform_hemisphere(u);
            wi.z = std::copysign(wi.z, wo.z);
            const double p = white.pdf(wo, wi, mode);
            mass += p;
            first += p * wi.y;
            energy += white.eval(wo, wi, mode).x * std::abs(wi.z);
        }
    constexpr double dw = std::numbers::pi / (n * n);
    if (!(std::abs(energy * dw - 1.0) < 3.0e-4 && std::abs(mass * dw - 1.0) < 3.0e-4))
        throw std::runtime_error("EON white furnace or PDF normalization");

    // 各次元の層化で一様ローブと CLTC の両方を標本化し，PDF の一次モーメントと比較する．
    double sampled_first = 0.0;
    constexpr int k = 32;
    for (int j = 0; j < k; ++j)
        for (int i = 0; i < k; ++i)
            for (int h = 0; h < k; ++h)
            {
                const BsdfSampleInput u{(h + (i + 0.5f) / k) / k, {(i + 0.5f) / k, (j + 0.5f) / k}};
                const auto s = white.sample(wo, u, mode);
                const float p = white.pdf(wo, s.wi, mode);
                if (!(p > 0.0f && std::abs(s.probability - p) < 1.0e-6f
                    && std::abs(length(s.wi) - 1.0f) < 1.0e-6f
                    && length(s.weight - white.eval(wo, s.wi, mode) * (std::abs(s.wi.z) / p)) < 1.0e-5f))
                    throw std::runtime_error("EON sample weight or PDF");
                sampled_first += s.wi.y;
            }
    if (!(std::abs(sampled_first / (k * k * k) - first * dw) < 0.005))
        throw std::runtime_error("EON CLTC mixture distribution");
}
} // namespace

int main()
try
{
    check_eval();
    check_mixture();
    check_integrals({0.0f, 0.0f, 1.0f}, 0.0f);
    check_integrals({0.0f, 0.0f, 1.0f}, 1.0f);
    check_integrals({0.0f, -0.8f, -0.6f}, 0.5f);
    check_integrals({0.0f, std::sqrt(0.99f), 0.1f}, 1.0f);
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << "EON test failed: " << error.what() << '\n';
    return 1;
}