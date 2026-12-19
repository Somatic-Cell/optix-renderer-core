#pragma once

#include <cuda_render_math/config.hpp>

#include <cassert>
#include <cstdint>

namespace renderer::emitter
{
struct AliasEntry
{
    std::uint32_t cutoff{};
    std::uint32_t alternate{};
};

static_assert(sizeof(AliasEntry) == 2 * sizeof(std::uint32_t));

// Lemire の整数区間サンプリング
template<class Generator>
[[nodiscard]] CUDA_RENDER_MATH_HD
std::uint32_t uniform_index(
    Generator& rng,
    std::uint32_t count
)
{
    assert(count > 0);

    std::uint64_t product =
        static_cast<std::uint64_t>(rng.next_uint32()) * count;

    auto low = static_cast<std::uint32_t>(product);

    if (low < count)
    {
        const auto threshold = (std::uint32_t{0} - count) % count;

        while (low < threshold)
        {
            product =
                static_cast<std::uint64_t>(rng.next_uint32()) * count;

            low = static_cast<std::uint32_t>(product);
        }
    }

    return static_cast<std::uint32_t>(product >> 32);
}

// column は一様な列番号，coin は独立な 32 bit 一様整数．自己参照の列は常に自分を返す．
[[nodiscard]] CUDA_RENDER_MATH_HD inline std::uint32_t sample_alias(
    const AliasEntry* entries, 
    std::uint32_t column, 
    std::uint32_t coin
) noexcept
{
    const auto& entry = entries[column];
    return coin < entry.cutoff ? column : entry.alternate;
}

} // namespace renderer::emitter
