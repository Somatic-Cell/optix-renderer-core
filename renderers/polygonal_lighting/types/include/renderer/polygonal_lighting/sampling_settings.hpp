#pragma once

#include <cstdint>
#include <stdexcept>

namespace renderer::polygonal_lighting
{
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