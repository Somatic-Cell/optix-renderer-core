#pragma once

#include <renderer/image_types/texture_image.hpp>
#include <cstddef>
#include <filesystem>
#include <span>

namespace renderer::image_io
{
[[nodiscard]] TextureImage read_image(const std::filesystem::path& path);
[[nodiscard]] TextureImage read_image(std::span<const std::byte> encoded);
} // namespace renderer::image_io
