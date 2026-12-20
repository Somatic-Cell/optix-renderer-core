#include "stb_reader.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace renderer::image_io::detail
{
namespace
{
struct StbiDeleter
{
    void operator()(void* p) const noexcept { stbi_image_free(p); }
};

template<class T>
TextureImage make_image(T* pixels, int width, int height, TextureFormat format)
{
    std::unique_ptr<T, StbiDeleter> owned(pixels);
    if (!owned)
    {
        const char* reason = stbi_failure_reason();
        throw std::runtime_error(std::string("Image decoding failed: ")
            + (reason ? reason : "unknown error"));
    }
    if (width <= 0 || height <= 0)
        throw std::runtime_error("Image has invalid dimensions");

    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    constexpr std::size_t pixel_bytes = 4 * sizeof(T);
    constexpr auto max = (std::numeric_limits<std::size_t>::max)();
    if (w > max / pixel_bytes || h > max / (w * pixel_bytes))
        throw std::overflow_error("Image size is too large");
    const auto row_pitch = w * pixel_bytes;
    const auto bytes = row_pitch * h;

    TextureImage image;
    image.format = format;
    image.levels.push_back({static_cast<std::uint32_t>(width),
        static_cast<std::uint32_t>(height), 0, row_pitch, bytes});
    image.data.resize(bytes);
    std::memcpy(image.data.data(), owned.get(), bytes);
    return image;
}
} // namespace

TextureImage read_stb(std::span<const std::byte> encoded)
{
    if (encoded.empty() || encoded.size() > static_cast<std::size_t>((std::numeric_limits<int>::max)()))
        throw std::invalid_argument("Encoded image is empty or exceeds stb_image input limits");
    const auto* bytes = reinterpret_cast<const stbi_uc*>(encoded.data());
    const int length = static_cast<int>(encoded.size());
    int width = 0, height = 0, components = 0;

    // HDR のときだけ float を要求する．LDR に対する暗黙の gamma 変換を避ける．
    if (stbi_is_hdr_from_memory(bytes, length))
    {
        auto* pixels = stbi_loadf_from_memory(bytes, length, &width, &height, &components, 4);
        return make_image(pixels, width, height, TextureFormat::rgba32_float);
    }
    if (stbi_is_16_bit_from_memory(bytes, length))
    {
        auto* pixels = stbi_load_16_from_memory(bytes, length, &width, &height, &components, 4);
        return make_image(pixels, width, height, TextureFormat::rgba16_unorm);
    }
    auto* pixels = stbi_load_from_memory(bytes, length, &width, &height, &components, 4);
    return make_image(pixels, width, height, TextureFormat::rgba8_unorm);
}
} // namespace renderer::image_io::detail
