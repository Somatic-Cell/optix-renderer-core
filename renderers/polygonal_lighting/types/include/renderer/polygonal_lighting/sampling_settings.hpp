#pragma once

#include <cstdint>
#include <stdexcept>

namespace renderer::polygonal_lighting
{
enum class Method : std::uint32_t { reference, ltc };
// glTF は既存の Fresnel 依存の拡散項．公開 LTC と比較する場合は両手法で Lambert を使う．
enum class GgxDiffuse : std::uint32_t { gltf, lambert };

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