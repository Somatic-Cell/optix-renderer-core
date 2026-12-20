#include <renderer/texture/texture_cache.hpp>
#include <renderer/image_io/image_reader.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

// 入力は image_io が復号した RGBA または BC4．BC5 の 1 ブロックは R，G の
// BC4 ブロックをこの順に並べたものなので，再圧縮せず同じ処理で結合できる．
template<std::size_t Bytes, unsigned int Channels = 4>
cuda::MipmappedArray2D upload_pair(CUcontext context, CUarray_format format,
    const TextureImage& x, unsigned int xc, const TextureImage& y, unsigned int yc)
{
    if (xc >= Channels || yc >= Channels)
        throw std::invalid_argument("Missing scalar texture channel");

    const auto& base = x.levels.front();
    cuda::MipmappedArray2D result(context, {base.width, base.height, format, 2},
        static_cast<unsigned int>(x.levels.size()));
    std::vector<std::byte> packed;
    for (unsigned int i = 0; i < result.level_count(); ++i)
    {
        const auto dst = cuda::get_mip_level(result.view(), i);
        const auto pitch = cuda::row_size_bytes(dst.descriptor);
        const auto rows = cuda::storage_row_count(dst.descriptor);
        packed.resize(cuda::checked_byte_size(rows, pitch));
        const auto& a = x.levels[i];
        const auto& b = y.levels[i];
        for (std::size_t row = 0; row < rows; ++row)
        {
            const auto* r = x.data.data() + a.offset + row * a.row_pitch + xc * Bytes;
            const auto* g = y.data.data() + b.offset + row * b.row_pitch + yc * Bytes;
            auto* out = packed.data() + row * pitch;
            for (std::size_t k = 0; k < pitch / (2 * Bytes); ++k)
            {
                std::memcpy(out + 2 * k * Bytes, r + k * Channels * Bytes, Bytes);
                std::memcpy(out + (2 * k + 1) * Bytes, g + k * Channels * Bytes, Bytes);
            }
        }
        cuda::copy_host_to_array(dst, cuda::make_full_array_region(dst), packed, pitch);
    }
    return result;
}

cuda::MipmappedArray2D try_pack(CUcontext context,
    const TextureImage& x, unsigned int xc, const TextureImage& y, unsigned int yc)
{
    if (x.format != y.format || x.levels.size() != y.levels.size()) return {};
    for (std::size_t i = 0; i < x.levels.size(); ++i)
        if (x.levels[i].width != y.levels[i].width || x.levels[i].height != y.levels[i].height)
            return {};

    using F = TextureFormat;
    switch (x.format)
    {
    case F::rgba8_unorm:  return upload_pair<1>(context, CU_AD_FORMAT_UNSIGNED_INT8, x, xc, y, yc);
    case F::rgba16_unorm: return upload_pair<2>(context, CU_AD_FORMAT_UNSIGNED_INT16, x, xc, y, yc);
    case F::rgba16_float: return upload_pair<2>(context, CU_AD_FORMAT_HALF, x, xc, y, yc);
    case F::rgba32_float: return upload_pair<4>(context, CU_AD_FORMAT_FLOAT, x, xc, y, yc);
    case F::bc4_unorm:    return upload_pair<8, 1>(context, CU_AD_FORMAT_BC5_UNORM, x, xc, y, yc);
    case F::bc4_snorm:    return upload_pair<8, 1>(context, CU_AD_FORMAT_BC5_SNORM, x, xc, y, yc);
    default: return {};
    }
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
    return load_impl(std::filesystem::absolute(path).lexically_normal(), usage, {});
}

TextureView TextureCache::load_impl(const std::filesystem::path& key, Usage usage, TextureImage image)
{
    auto [it, inserted] = entries_.try_emplace(key);
    try
    {
        auto& entry = it->second;
        if (inserted)
        {
            if (image.levels.empty()) image = image_io::read_image(key);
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

std::array<TextureView, 2> TextureCache::load_data_pair(
    const std::filesystem::path& x, unsigned int xc, const std::filesystem::path& y, unsigned int yc)
{
    const auto a = std::filesystem::absolute(x).lexically_normal();
    const auto b = std::filesystem::absolute(y).lexically_normal();
    if (a == b)
        throw std::invalid_argument("Data pair requires two distinct images");

    const PairKey key{a, xc, b, yc};
    auto it = pairs_.find(key);
    if (it == pairs_.end())
    {
        // 片方でも単独で転送済みなら既存の配列を共有する．
        if (entries_.contains(a) || entries_.contains(b))
            return {load_impl(a, Usage::data, {}), load_impl(b, Usage::data, {})};

        try
        {
            auto r = image_io::read_image(a);
            auto g = image_io::read_image(b);
            Entry entry;
            entry.array = try_pack(context_, r, xc, g, yc);
            if (!entry.array.is_valid())
                return {load_impl(a, Usage::data, std::move(r)), load_impl(b, Usage::data, std::move(g))};

            entry.linear = make_sampler(entry.array, false);
            it = pairs_.emplace(key, std::move(entry)).first;
        }
        catch (const std::exception& e)
        {
            const auto names = a.u8string() + u8"', '" + b.u8string();
            throw std::runtime_error("Textures '" + std::string(names.begin(), names.end()) + "': " + e.what());
        }
    }
    const auto& entry = it->second;
    const TextureView view{entry.linear.handle(), 2, entry.array.base_descriptor().format == CU_AD_FORMAT_BC5_SNORM};
    return {view, view};
}
} // namespace renderer::texture
