#include "dds_reader.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

#define TINYDDSLOADER_IMPLEMENTATION
#include <tinyddsloader.h>

namespace renderer::image_io::detail
{
namespace
{
using DDS   = tinyddsloader::DDSFile;
using DXGI  = DDS::DXGIFormat;

struct FormatInfo
{
    TextureFormat   format;
    TextureEncoding encoding;
    unsigned int    block_bytes;
    unsigned int    bytes_per_pixel;
};

FormatInfo format_info(DXGI format)
{
    using F = TextureFormat;
    using E = TextureEncoding;
    switch (format)
    {
    case DXGI::R8G8B8A8_UNorm:      return {F::rgba8_unorm,     E::linear,  0,  4};
    case DXGI::R8G8B8A8_UNorm_SRGB: return {F::rgba8_unorm,     E::srgb,    0,  4};
    case DXGI::R16G16B16A16_UNorm:  return {F::rgba16_unorm,    E::linear,  0,  8};
    case DXGI::R16G16B16A16_Float:  return {F::rgba16_float,    E::linear,  0,  8};
    case DXGI::R32G32B32A32_Float:  return {F::rgba32_float,    E::linear,  0,  16};
    
    case DXGI::BC1_UNorm:           return {F::bc1_unorm,       E::linear,  8,  0};
    case DXGI::BC1_UNorm_SRGB:      return {F::bc1_unorm,       E::srgb,    8,  0};
    
    case DXGI::BC2_UNorm:           return {F::bc2_unorm,       E::linear,  16, 0};
    case DXGI::BC2_UNorm_SRGB:      return {F::bc2_unorm,       E::srgb,    16, 0};
    
    case DXGI::BC3_UNorm:           return {F::bc3_unorm,       E::linear,  16, 0};
    case DXGI::BC3_UNorm_SRGB:      return {F::bc3_unorm,       E::srgb,    16, 0};
    
    case DXGI::BC4_UNorm:           return {F::bc4_unorm,       E::linear,  8,  0};
    case DXGI::BC4_SNorm:           return {F::bc4_snorm,       E::linear,  8,  0};
    
    case DXGI::BC5_UNorm:           return {F::bc5_unorm,       E::linear,  16, 0};
    case DXGI::BC5_SNorm:           return {F::bc5_snorm,       E::linear,  16, 0};
    
    case DXGI::BC6H_UF16:           return {F::bc6h_ufloat,     E::linear,  16, 0};
    case DXGI::BC6H_SF16:           return {F::bc6h_sfloat,     E::linear,  16, 0};
    
    case DXGI::BC7_UNorm:           return {F::bc7_unorm,       E::linear,  16, 0};
    case DXGI::BC7_UNorm_SRGB:      return {F::bc7_unorm,       E::srgb,    16, 0};
    
    default: throw std::runtime_error("Unsupported DDS pixel format");
    }
}

// tinyddsloader 内部の32-bit演算とポインタ操作の前に，寸法とデータ長を検査する
void preflight(std::span<const std::byte> encoded)
{
    if constexpr (std::endian::native != std::endian::little)
    {
        throw std::runtime_error("DDS reader requires a little-endian host");
    }

    if (encoded.size() < 128 || std::memcmp(encoded.data(), "DDS ", 4) != 0)
    {
        throw std::runtime_error("Invalid DDS header");

    }

    DDS::Header header{};
    std::memcpy(&header, encoded.data() + 4, sizeof(header));

    if (header.m_size != 124 || header.m_pixelFormat.m_size != 32)
        throw std::runtime_error("Invalid DDS header size");
    if (!header.m_width || !header.m_height)
        throw std::runtime_error("Invalid DDS image dimensions");
    if ((header.m_caps2 & 0x0020fe00u) != 0 ||
        (header.m_flags & 0x00800000u) != 0)
        throw std::runtime_error("DDS cubemaps and volumes are not supported");

    const bool dx10 = (header.m_pixelFormat.m_flags & 4u) &&
        header.m_pixelFormat.m_fourCC == DDS::MakeFourCC('D', 'X', '1', '0');
    std::size_t offset = 128;
    DXGI format{};
    if (dx10)
    {
        if (encoded.size() < 148)
            throw std::runtime_error("Truncated DDS DX10 header");
        DDS::HeaderDXT10 extended{};
        std::memcpy(&extended, encoded.data() + 128, sizeof(extended));
        if (extended.m_resourceDimension != DDS::TextureDimension::Texture2D ||
            extended.m_arraySize != 1 || (extended.m_miscFlag & 4u))
            throw std::runtime_error("Only a single 2D DDS texture is supported");
        format = extended.m_format;
        offset = 148;
    }
    else
    {
        format = DDS::GetDXGIFormat(header.m_pixelFormat);
    }
    const auto info = format_info(format);
    auto mip_count = header.m_mipMapCount ? header.m_mipMapCount : 1u;
    unsigned int max_mips = 1;
    for (auto d = std::max(header.m_width, header.m_height); d > 1; d /= 2)
        ++max_mips;
    if (mip_count > max_mips)
        throw std::runtime_error("Invalid DDS mip count");
    std::uint64_t width = header.m_width, height = header.m_height;
    for (unsigned int i = 0; i < mip_count; ++i)
    {
        const auto max = std::uint64_t{(std::numeric_limits<std::uint32_t>::max)()};
        // tinyddsloader 内の 32-bit 演算を先に保護する．
        if (width > (max - 7) / 128 || height > max - 3)
            throw std::runtime_error("DDS dimensions exceed reader limits");
        const std::uint64_t row = info.block_bytes
            ? ((width + 3) / 4) * info.block_bytes
            : width * info.bytes_per_pixel;
        const std::uint64_t rows = info.block_bytes ? ((height + 3) / 4) : height;
        const std::uint64_t size = row * rows;
        if (row > max || size > max)
            throw std::runtime_error("DDS dimensions exceed reader limits");
        if (offset > encoded.size() || size > encoded.size() - offset)
            throw std::runtime_error("Truncated DDS image data");
        if (i == 0 && !info.block_bytes && (header.m_flags & 8u) &&
            header.m_pitchOrLinerSize != row)
            throw std::runtime_error("DDS padded row pitch is not supported");
        offset += static_cast<std::size_t>(size);
        width = std::max<std::uint64_t>(1, width / 2);
        height = std::max<std::uint64_t>(1, height / 2);
    }
}
} // namespace

TextureImage read_dds(std::span<const std::byte> encoded)
{
    preflight(encoded);
    DDS file;
    const auto result = file.Load(
        reinterpret_cast<const std::uint8_t*>(encoded.data()), encoded.size());
    if (result != tinyddsloader::Success)
        throw std::runtime_error("Failed to read DDS data");

    const auto info = format_info(file.GetFormat());
    TextureImage image;
    image.format = info.format;
    image.encoding = info.encoding;
    image.levels.reserve(file.GetMipCount());
    for (std::uint32_t i = 0; i < file.GetMipCount(); ++i)
    {
        const auto* mip = file.GetImageData(i);
        if (!mip || !mip->m_mem)
            throw std::runtime_error("Missing DDS mip level");
        const auto offset = image.data.size();
        image.data.resize(offset + mip->m_memSlicePitch);
        std::memcpy(image.data.data() + offset, mip->m_mem, mip->m_memSlicePitch);
        image.levels.push_back({
            mip->m_width, mip->m_height, offset, mip->m_memPitch, mip->m_memSlicePitch});
    }
    return image;
}
} // namespace renderer::image_io::detail
