#pragma once

#include <renderer/image_types/texture_image.hpp>
#include <cstddef>
#include <span>

namespace renderer::image_io::detail
{
[[nodiscard]] TextureImage read_dds(std::span<const std::byte> encoded);
}
