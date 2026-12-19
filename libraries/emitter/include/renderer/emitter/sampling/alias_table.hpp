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


} // namespace renderer::emitter