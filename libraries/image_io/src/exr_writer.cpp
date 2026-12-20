#include <renderer/image_io/exr_writer.hpp>
#include <OpenEXR/ImfChannelList.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfIO.h>
#include <OpenEXR/ImfOutputFile.h>

#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>

namespace renderer::image_io
{
namespace
{
namespace exr = OPENEXR_IMF_NAMESPACE;

void validate_image(HostRGB32fImageView image)
{
    validate_exr_dimensions(image.width, image.height);
    const auto n = static_cast<std::uint64_t>(image.width) * image.height;
    if (n > (std::numeric_limits<std::size_t>::max)() / sizeof(RGB32f)
        || image.bytes.size() != static_cast<std::size_t>(n) * sizeof(RGB32f))
        throw std::invalid_argument("Linear image dimensions do not match its pixel count");
}

// Windows の Unicode パスと排他的作成を扱うため，既に開いた FILE を借用する
class FileStream final : public exr::OStream
{
public:
    explicit FileStream(std::FILE* file) : exr::OStream("<output>"), file_(file) {}
    void write(const char data[], int count) override
    {
        if (count < 0 || std::fwrite(data, 1, static_cast<std::size_t>(count), file_) != static_cast<std::size_t>(count))
            throw std::runtime_error("Failed to write EXR data");
    }
    std::uint64_t tellp() override
    {
#ifdef _WIN32
        const auto position = ::_ftelli64(file_);
#else
        const auto position = ::ftello(file_);
#endif
        if (position < 0) throw std::runtime_error("Failed to obtain EXR output position");
        return static_cast<std::uint64_t>(position);
    }
    void seekp(std::uint64_t position) override
    {
        if (position > static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)()))
            throw std::runtime_error("EXR output position exceeds the file API limit");
#ifdef _WIN32
        const int result = ::_fseeki64(file_, static_cast<std::int64_t>(position), SEEK_SET);
#else
        const int result = ::fseeko(file_, static_cast<off_t>(position), SEEK_SET);
#endif
        if (result != 0) throw std::runtime_error("Failed to seek in EXR output");
    }
private:
    std::FILE* file_;
};

void encode(std::FILE* file, HostRGB32fImageView image)
{
    exr::Header header(static_cast<int>(image.width), static_cast<int>(image.height));
    header.compression() = exr::ZIP_COMPRESSION;
    header.channels().insert("R", exr::Channel(exr::FLOAT));
    header.channels().insert("G", exr::Channel(exr::FLOAT));
    header.channels().insert("B", exr::Channel(exr::FLOAT));
    exr::FrameBuffer frame;
    const auto pixel_stride = sizeof(RGB32f);
    const auto row_stride = static_cast<std::size_t>(image.width) * pixel_stride;
    auto* base = reinterpret_cast<const char*>(image.bytes.data());
    frame.insert("R", exr::Slice(exr::FLOAT, const_cast<char*>(base + offsetof(RGB32f, r)), pixel_stride, row_stride));
    frame.insert("G", exr::Slice(exr::FLOAT, const_cast<char*>(base + offsetof(RGB32f, g)), pixel_stride, row_stride));
    frame.insert("B", exr::Slice(exr::FLOAT, const_cast<char*>(base + offsetof(RGB32f, b)), pixel_stride, row_stride));
    FileStream stream(file);
    exr::OutputFile output(stream, header);
    output.setFrameBuffer(frame);
    output.writePixels(static_cast<int>(image.height));
}

std::FILE* open_file(const std::filesystem::path& path, bool exclusive, int& error)
{
    std::FILE* file = nullptr;
#ifdef _WIN32
    error = ::_wfopen_s(&file, path.c_str(), exclusive ? L"wbx" : L"wb");
#else
    file = std::fopen(path.c_str(), exclusive ? "wbx" : "wb");
    error = file ? 0 : errno;
#endif
    return file;
}

void encode_and_close(std::FILE* file, const std::filesystem::path& path, HostRGB32fImageView image, bool remove_on_failure)
{
    try
    {
        encode(file, image);
        const int close_result = std::fclose(file);
        file = nullptr;
        if (close_result != 0) throw std::runtime_error("Failed to close EXR output");
    }
    catch (...)
    {
        if (file) std::fclose(file);
        if (remove_on_failure)
        {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
        throw;
    }
}
} // namespace

void validate_exr_dimensions(std::uint32_t width, std::uint32_t height)
{
    constexpr auto max = static_cast<std::uint32_t>((std::numeric_limits<int>::max)());
    if (width == 0 || height == 0 || width > max || height > max)
        throw std::invalid_argument("EXR dimensions must be positive and fit in int");
    const auto count = static_cast<std::uint64_t>(width) * height;
    if (count > (std::numeric_limits<std::size_t>::max)() / sizeof(RGB32f))
        throw std::length_error("EXR image size exceeds addressable memory");
}

void write_exr(const std::filesystem::path& path, HostRGB32fImageView image)
{
    validate_image(image);
    int error = 0;
    auto* file = open_file(path, false, error);
    if (!file) throw std::filesystem::filesystem_error("Cannot open EXR", path, {error, std::generic_category()});
    encode_and_close(file, path, image, false);
}

void write_exr(const std::filesystem::path& path, const RGB32fImage& image)
{
    write_exr(path, HostRGB32fImageView{image.width, image.height, std::as_bytes(std::span(image.pixels))});
}

std::filesystem::path write_new_exr(const std::filesystem::path& requested, HostRGB32fImageView image)
{
    if (!requested.has_filename() || requested.filename() == "." || requested.filename() == ".."
        || requested.native().find(std::filesystem::path::value_type{}) != std::filesystem::path::string_type::npos)
        throw std::invalid_argument("An EXR filename is required");
    validate_image(image);
    for (int suffix = 0; suffix <= 9999; ++suffix)
    {
        auto path = requested;
        if (suffix != 0)
        {
            auto name = requested.stem();
            const auto digits = std::to_string(suffix);
            name += "_";
            name += std::string(4 - digits.size(), '0');
            name += digits;
            name += requested.extension();
            path.replace_filename(name);
        }
        int error = 0;
        auto* file = open_file(path, true, error);
        if (!file && error == EEXIST) continue;
        if (!file) throw std::filesystem::filesystem_error("Cannot create EXR", path, {error, std::generic_category()});
        encode_and_close(file, path, image, true);
        return path;
    }
    throw std::filesystem::filesystem_error("No unused EXR filename", requested, std::make_error_code(std::errc::file_exists));
}
} // namespace renderer::image_io
