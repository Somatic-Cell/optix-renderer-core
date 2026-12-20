#include <renderer/image_io/image_reader.hpp>
#include "stb_reader.hpp"
#include "dds_reader.hpp"
#include "exr_reader.hpp"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace renderer::image_io
{
TextureImage read_image(std::span<const std::byte> encoded)
{
    const auto byte = [&](std::size_t i) { return std::to_integer<unsigned char>(encoded[i]); };
    if (encoded.size() >= 4 && byte(0) == 'D' && byte(1) == 'D' && byte(2) == 'S' && byte(3) == ' ')
        return detail::read_dds(encoded);
    if (encoded.size() >= 4 && byte(0) == 0x76 && byte(1) == 0x2f && byte(2) == 0x31 && byte(3) == 0x01)
        return detail::read_exr(encoded);
    return detail::read_stb(encoded);
}

TextureImage read_image(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open image file");
    const auto end = file.tellg();
    if (end < 0 || static_cast<std::uintmax_t>(end) > (std::numeric_limits<std::size_t>::max)()
        || static_cast<std::uintmax_t>(end) > static_cast<std::uintmax_t>((std::numeric_limits<std::streamsize>::max)()))
        throw std::runtime_error("Image file size is invalid");
    std::vector<std::byte> bytes(static_cast<std::size_t>(end));
    file.seekg(0);
    if (!file || (!bytes.empty() && !file.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()))))
        throw std::runtime_error("Cannot read image file");
    try { return read_image(bytes); }
    catch (const std::exception& e) { throw std::runtime_error("Cannot decode image: " + std::string(e.what())); }
}
} // namespace renderer::image_io
