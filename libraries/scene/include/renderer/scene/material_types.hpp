#pragma once

#include <cstdint>

namespace renderer::scene
{

enum class TextureChannel : std::uint8_t
{
    red,
    green,
    blue,
    alpha
};

enum class AlphaMode : std::uint8_t
{
    opaque,
    mask,
    blend
};

} // namespace renderer::scene
