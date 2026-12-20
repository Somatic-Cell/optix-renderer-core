#pragma once

#include <renderer/image_types/image.hpp>
#include <cstdint>
#include <filesystem>

namespace renderer::image_io
{
// FLOAT RGB の OpenEXR で表現できる画像サイズかを検証する．
void validate_exr_dimensions(std::uint32_t width, std::uint32_t height);

// 既存のファイルを上書きする．画素値は線形 RGB のまま FLOAT で格納する．
void write_exr(const std::filesystem::path& path, HostRGB32fImageView image);
void write_exr(const std::filesystem::path& path, const RGB32fImage& image);

// 既存ファイルを上書きせず，衝突時は _0001 から _9999 を試す．
[[nodiscard]] std::filesystem::path write_new_exr(
    const std::filesystem::path& requested, HostRGB32fImageView image);
} // namespace renderer::image_io