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

// count > 0 は呼び出し側の前提．剰余の偏りを除くため，乱数の消費数は可変になる
template<class Generator>
[[nodiscard]] CUDA_RENDER_MATH_HD std::uint32_t uniform_index(Generator& rng, std::uint32_t count)
{
    assert(count > 0);
    const auto threshold = (std::uint32_t{0} - count) % count;
    std::uint32_t bits;
    do { bits = rng.next_uint32(); } while (bits < threshold);
    return bits % count;
}

// column は一様な列番号，coin は独立な 32 bit 一様整数．自己参照の列は常に自分を返す．
[[nodiscard]] CUDA_RENDER_MATH_HD inline std::uint32_t sample_alias(
    const AliasEntry* entries, 
    std::uint32_t column, 
    std::uint32_t coin
) noexcept
{
    const auto& entry = entries[column];
    return entry.alternate == column || coin < entry.cutoff ? column : entry.alternate;
}

} // namespace renderer::emitter
