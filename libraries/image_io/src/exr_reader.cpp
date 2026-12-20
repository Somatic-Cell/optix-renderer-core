#include "exr_reader.hpp"

#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfInputFile.h>
#include <OpenEXR/ImfIO.h>
#include <OpenEXR/ImfTileDescription.h>
#include <OpenEXR/ImfVersion.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace renderer::image_io::detail
{
namespace
{
namespace exr = OPENEXR_IMF_NAMESPACE;

class MemoryStream final : public exr::IStream
{
public:
    explicit MemoryStream(std::span<const std::byte> bytes)
        : exr::IStream("<memory>"), bytes_(bytes) {}

    bool read(char destination[], int count) override
    {
        if (count < 0 || static_cast<std::size_t>(count) > bytes_.size() - position_)
            throw std::runtime_error("Unexpected end of EXR input");
        const auto n = static_cast<std::size_t>(count);
        if (n) std::memcpy(destination, bytes_.data() + position_, n);
        position_ += n;
        return position_ < bytes_.size();
    }

    std::uint64_t tellg() override { return position_; }

    void seekg(std::uint64_t position) override
    {
        if (position > bytes_.size())
            throw std::runtime_error("EXR seek is outside the input");
        position_ = static_cast<std::size_t>(position);
    }

private:
    std::span<const std::byte> bytes_;
    std::size_t position_ = 0;
};

std::uint32_t read_u32_le(const std::byte* p)
{
    return std::to_integer<std::uint32_t>(p[0]) |
        (std::to_integer<std::uint32_t>(p[1]) << 8) |
        (std::to_integer<std::uint32_t>(p[2]) << 16) |
        (std::to_integer<std::uint32_t>(p[3]) << 24);
}
} // namespace

TextureImage read_exr(std::span<const std::byte> encoded)
{
    if (encoded.size() < 8 || read_u32_le(encoded.data()) != 20000630u)
        throw std::invalid_argument("Invalid EXR signature");

    const auto version = static_cast<int>(read_u32_le(encoded.data() + 4));
    if (exr::isMultiPart(version) || exr::isNonImage(version))
        throw std::invalid_argument("Multipart and deep EXR images are not supported");

    MemoryStream stream(encoded);
    exr::InputFile file(stream);
    const auto& header = file.header();
    if (header.hasTileDescription() && header.tileDescription().mode != exr::ONE_LEVEL)
        throw std::invalid_argument("EXR files with multiple tiled levels are not supported");

    const auto window = header.dataWindow();
    const auto width = static_cast<std::int64_t>(window.max.x) - window.min.x + 1;
    const auto height = static_cast<std::int64_t>(window.max.y) - window.min.y + 1;
    if (width <= 0 || height <= 0 ||
        static_cast<std::uint64_t>(width) > (std::numeric_limits<std::uint32_t>::max)() ||
        static_cast<std::uint64_t>(height) > (std::numeric_limits<std::uint32_t>::max)())
        throw std::invalid_argument("Invalid EXR data window");

    constexpr auto max_size = (std::numeric_limits<std::size_t>::max)();
    constexpr std::size_t pixel_bytes = 4 * sizeof(float);
    const auto w = static_cast<std::size_t>(width);
    const auto h = static_cast<std::size_t>(height);
    if (w > max_size / pixel_bytes || h > max_size / (w * pixel_bytes))
        throw std::overflow_error("EXR image size exceeds addressable memory");
    const auto row_pitch = w * pixel_bytes;
    const auto byte_count = row_pitch * h;

    const auto& channels = header.channels();
    const bool has_rgb = channels.findChannel("R") && channels.findChannel("G") && channels.findChannel("B");
    const bool has_y = channels.findChannel("Y") != nullptr;
    if (!has_rgb && !has_y)
        throw std::invalid_argument("EXR requires R, G and B channels, or a Y channel");
    const char* names[4] = { has_rgb ? "R" : "Y", "G", "B", "A" };
    for (const auto* name : names)
    {
        const auto* c = channels.findChannel(name);
        if (c && (c->xSampling != 1 || c->ySampling != 1))
            throw std::invalid_argument("Subsampled EXR channels are not supported");
    }

    std::vector<float> pixels(byte_count / sizeof(float), 0.0f);
    exr::FrameBuffer buffer;
    if (has_rgb)
    {
        for (int i = 0; i < 4; ++i)
            buffer.insert(names[i], exr::Slice::Make(exr::FLOAT, pixels.data() + i, window,
                pixel_bytes, row_pitch, 1, 1, i == 3 ? 1.0 : 0.0));
    }
    else
    {
        buffer.insert("Y", exr::Slice::Make(exr::FLOAT, pixels.data(), window, pixel_bytes, row_pitch));
        buffer.insert("A", exr::Slice::Make(exr::FLOAT, pixels.data() + 3, window,
            pixel_bytes, row_pitch, 1, 1, 1.0));
    }
    file.setFrameBuffer(buffer);
    file.readPixels(window.min.y, window.max.y);
    if (!has_rgb)
        for (std::size_t i = 0; i < pixels.size(); i += 4)
            pixels[i + 1] = pixels[i + 2] = pixels[i];

    TextureImage result;
    result.format = TextureFormat::rgba32_float;
    result.encoding = TextureEncoding::linear;
    result.levels.push_back({static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height), 0, row_pitch, byte_count});
    result.data.resize(byte_count);
    std::memcpy(result.data.data(), pixels.data(), byte_count);
    return result;
}
} // namespace renderer::image_io::detail
