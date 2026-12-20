#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace renderer
{
// 数値表現の形式と圧縮方式のみ表す．色空間は利用するテクスチャの用途で決める
enum class TextureFormat
{
    rgba8_unorm,
    rgba16_unorm,
    rgba16_float,
    rgba32_float,
    bc1_unorm,
    bc2_unorm,
    bc3_unorm,
    bc4_unorm,
    bc4_snorm,
    bc5_unorm,
    bc5_snorm,
    bc6h_ufloat,
    bc6h_sfloat,
    bc7_unorm
};

// DDS 等のファイルが明示する情報．未指定なら材質や呼び出し側が決める
enum class TextureEncoding { 
    unspecified, 
    linear, 
    srgb 
};

struct MipLevel
{
    std::uint32_t width{};
    std::uint32_t height{};
    std::size_t offset{};
    std::size_t row_pitch{};
    std::size_t size_bytes{};
};

struct TextureImage
{
    TextureFormat format{};
    TextureEncoding encoding = TextureEncoding::unspecified;
    std::vector<MipLevel> levels;
    std::vector<std::byte> data;
};
} // namespace renderer