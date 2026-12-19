#pragma once

#include <cstdint>
#include <stdexcept>

namespace renderer::simple_raytracer
{
struct DirectLightingSettings
{
    std::uint32_t light_samples = 64; // 一画素につき，一灯を選ぶ推定を繰り返す回数
    std::uint64_t seed = 1;
    bool shadows = true;
};

inline void validate_direct_lighting(const DirectLightingSettings& settings)
{
    if (settings.light_samples == 0)
        throw std::invalid_argument("light_samples must be positive");
}
} // namespace renderer::simple_raytracer
