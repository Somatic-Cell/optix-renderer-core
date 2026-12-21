#pragma once

#include <renderer/polygonal_lighting/medium_settings.hpp>
#include <cstdint>
#include <stdexcept>

namespace renderer::polygonal_lighting
{
enum class Method : std::uint32_t { reference, ltc, kt2025, cltc, cltc_uniform };

[[nodiscard]] constexpr bool is_cltc(Method method) noexcept
{
    return method == Method::cltc || method == Method::cltc_uniform;
}

[[nodiscard]] constexpr const char* method_name(Method method) noexcept
{
    switch (method)
    {
    case Method::reference: return "Monte Carlo";
    case Method::ltc: return "LTC (Heitz)";
    case Method::kt2025: return "KT 2025";
    case Method::cltc: return "CLTC";
    case Method::cltc_uniform: return "CLTC + Uniform";
    }
    return "Unknown";
}

// glTF は既存の Fresnel 依存の拡散項．公開 LTC と比較する場合は両手法で Lambert を使う．
enum class GgxDiffuse : std::uint32_t { gltf, lambert };

inline void validate_medium(const std::optional<MediumSettings>& medium, Method method, bool explicit_lights)
{
    if (!medium)
    {
        if (method == Method::kt2025) throw std::invalid_argument("kt2025 requires medium");
        return;
    }
    if (method != Method::kt2025 && method != Method::reference)
        throw std::invalid_argument("Use kt2025 or reference with a medium");
    if (!explicit_lights) throw std::invalid_argument("A medium requires explicit polygon lights");
    const auto& m = *medium;
    const auto valid = [](float v) { return v >= 0 && std::isfinite(v); };
    const auto unit = [](float v) { return v >= 0 && v <= 1; };
    if (!valid(m.sigma_t.x) || !valid(m.sigma_t.y) || !valid(m.sigma_t.z))
        throw std::invalid_argument("medium.sigma_t must be finite and nonnegative");
    if (!unit(m.albedo.x) || !unit(m.albedo.y) || !unit(m.albedo.z))
        throw std::invalid_argument("medium.albedo must be in [0, 1]");
    if (!(m.g >= -0.99f && m.g <= 0.99f))
        throw std::invalid_argument("medium.g must be in the published LUT range [-0.99, 0.99]");
    if (!valid(m.miss_distance) || m.miss_distance == 0)
        throw std::invalid_argument("medium.miss_distance must be positive and finite");
    if (m.quadrature_intervals == 0)
        throw std::invalid_argument("medium.quadrature_intervals must be positive");
}

// 光源数に関係なく，発光する配置ごとに同じ数の面積標本を取る．
struct SamplingSettings
{
    std::uint32_t samples_per_light = 64;
    std::uint64_t seed = 1;
};

inline void validate_sampling(const SamplingSettings& settings)
{
    if (settings.samples_per_light == 0)
        throw std::invalid_argument("samples_per_light must be positive");
}
} // namespace renderer::polygonal_lighting