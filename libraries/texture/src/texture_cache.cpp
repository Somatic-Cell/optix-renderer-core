#include <renderer/texture/texture_cache.hpp>
#include <renderer/image_io/image_reader.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace renderer::texture
{
namespace cuda = cuda_driver_wrapper;
namespace
{
bool color_is_srgb(const TextureImage& image)
{
    if (image.encoding != TextureEncoding::unspecified)
        return image.encoding == TextureEncoding::srgb;

    // PNG / JPEG の色情報は sRGB，浮動小数点の HDR 画像は linear として扱う．
    using F = TextureFormat;
    return image.format == F::rgba8_unorm || image.format == F::rgba16_unorm
        || image.format == F::bc1_unorm || image.format == F::bc2_unorm
        || image.format == F::bc3_unorm || image.format == F::bc7_unorm;
}

// 16 bit PNG のみ，補間前に RGB を線形化する．アルファには伝達関数を適用しない．
// 入力は image_io が生成した非圧縮 RGBA16 画像．
TextureImage linearize_rgba16(const TextureImage& image)
{
    if (image.format != TextureFormat::rgba16_unorm)
        throw std::invalid_argument("Expected RGBA16 for sRGB conversion");
    TextureImage result;
    result.format = TextureFormat::rgba32_float;
    result.encoding = TextureEncoding::linear;
    for (const auto& level : image.levels)
    {
        const auto pitch = cuda::checked_byte_size(level.width, 4 * sizeof(float));
        const auto bytes = cuda::checked_byte_size(level.height, pitch);
        const auto offset = result.data.size();
        if (bytes > result.data.max_size() - offset)
            throw std::length_error("Converted texture is too large");
        result.data.resize(offset + bytes);
        result.levels.push_back({level.width, level.height, offset, pitch, bytes});
        for (std::size_t y = 0; y < level.height; ++y)
        {
            const auto* src = image.data.data() + level.offset + y * level.row_pitch;
            auto* dst = result.data.data() + offset + y * pitch;
            for (std::size_t x = 0; x < level.width; ++x)
            {
                std::array<std::uint16_t, 4> input;
                std::array<float, 4> output;
                std::memcpy(input.data(), src + x * sizeof(input), sizeof(input));
                for (unsigned int c = 0; c < 3; ++c)
                {
                    const float v = input[c] / 65535.0f;
                    output[c] = v <= 0.04045f ? v / 12.92f : std::pow((v + 0.055f) / 1.055f, 2.4f);
                }
                output[3] = input[3] / 65535.0f;
                std::memcpy(dst + x * sizeof(output), output.data(), sizeof(output));
            }
        }
    }
    return result;
}

cuda::TextureObject make_sampler(const cuda::MipmappedArray2D& array, bool srgb)
{
    cuda::MipmappedTexture2DDescriptor desc;
    desc.sampling.address_mode_u = CU_TR_ADDRESS_MODE_WRAP;
    desc.sampling.address_mode_v = CU_TR_ADDRESS_MODE_WRAP;
    desc.sampling.filter_mode = CU_TR_FILTER_MODE_LINEAR;
    desc.sampling.srgb = srgb;
    desc.mipmap_filter_mode = CU_TR_FILTER_MODE_LINEAR;
    return cuda::TextureObject(array.view(), desc);
}
} // namespace

TextureView TextureCache::load(const std::filesystem::path& path, Usage usage)
{
    const auto key = std::filesystem::absolute(path).lexically_normal();
    auto [it, inserted] = entries_.try_emplace(key);
    try
    {
        auto& entry = it->second;
        TextureImage image;
        if (inserted)
        {
            image = image_io::read_image(key);
            entry.color_is_srgb = color_is_srgb(image);
            if (entry.color_is_srgb && image.format == TextureFormat::rgba16_unorm)
                entry.linearized16 = std::make_unique<cuda::MipmappedArray2D>();
        }

        const bool srgb = usage == Usage::color && entry.color_is_srgb;
        const bool convert = srgb && entry.linearized16;
        auto& array = convert ? *entry.linearized16 : entry.array;
        if (!array.is_valid())
        {
            // 16 bit PNG を色とデータの両方で使う場合だけ，もう一方の表現を後から読み込む
            if (!inserted) image = image_io::read_image(key);
            if (convert) image = linearize_rgba16(image);
            array = upload_texture(context_, image);
        }
        auto& sampler = srgb ? entry.srgb : entry.linear;
        if (!sampler.is_valid())
            sampler = make_sampler(array, srgb && !convert);
        const auto desc = array.base_descriptor();
        return {sampler.handle(), desc.num_channels,
            desc.format == CU_AD_FORMAT_BC4_SNORM || desc.format == CU_AD_FORMAT_BC5_SNORM};
    }
    catch (const std::exception& e)
    {
        if (inserted) entries_.erase(it);
        const auto name = key.u8string();
        throw std::runtime_error("Texture '" + std::string(name.begin(), name.end()) + "': " + e.what());
    }
}
} // namespace renderer::texture
