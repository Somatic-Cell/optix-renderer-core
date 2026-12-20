#include <renderer/image_io/image_reader.hpp>
#include <renderer/image_types/texture_image.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace
{
using renderer::TextureImage;
using renderer::TextureFormat;
using renderer::TextureEncoding;
using renderer::image_io::read_image;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

std::vector<std::byte> bytes_from(const std::filesystem::path& path)
{
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("テスト画像を開けません");
    std::vector<char> contents{std::istreambuf_iterator<char>(file), {}};
    std::vector<std::byte> result(contents.size());
    std::memcpy(result.data(), contents.data(), contents.size());
    return result;
}

template<class T>
T channel(const TextureImage& image, std::size_t index)
{
    require((index + 1) * sizeof(T) <= image.data.size(), "画像データが不足しています");
    T value{};
    std::memcpy(&value, image.data.data() + index * sizeof(T), sizeof(T));
    return value;
}

bool near(float a, float b, float epsilon = 0.005f)
{
    return std::abs(a - b) <= epsilon;
}

void check_common(const TextureImage& image, TextureFormat format,
    std::size_t width, std::size_t height, std::size_t row_bytes)
{
    require(image.format == format, "画像形式が違います");
    require(image.levels.size() == 1, "通常画像のMip数が違います");
    require(image.levels[0].width == width && image.levels[0].height == height,
        "画像寸法が違います");
    require(image.levels[0].offset == 0 && image.levels[0].row_pitch == row_bytes
        && image.levels[0].size_bytes == row_bytes * height
        && image.data.size() == row_bytes * height, "画像レイアウトが違います");
}

template<class F> void rejects(F operation, const char* message)
{
    try { operation(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error(message);
}

void check_png_jpeg_hdr(const std::filesystem::path& dir)
{
    const auto png_bytes = bytes_from(dir / "rgba.png");
    const auto png = read_image(png_bytes);
    check_common(png, TextureFormat::rgba8_unorm, 1, 1, 4);
    require(channel<std::uint8_t>(png, 0) == 64 && channel<std::uint8_t>(png, 1) == 128
        && channel<std::uint8_t>(png, 2) == 255 && channel<std::uint8_t>(png, 3) == 32,
        "PNG が変更されました");
    const auto from_path = read_image(dir / "rgba.png");
    require(from_path.data == png.data, "PNG のパス入力とメモリ入力が異なります");

    const auto oriented = read_image(dir / "orientation.png");
    check_common(oriented, TextureFormat::rgba8_unorm, 2, 2, 8);
    require(channel<std::uint8_t>(oriented, 0) == 255
        && channel<std::uint8_t>(oriented, 1) == 0
        && channel<std::uint8_t>(oriented, 8) == 0
        && channel<std::uint8_t>(oriented, 10) == 255,
        "PNG の上下の行順が変わりました");

    const auto jpeg = read_image(dir / "gray.jpg");
    check_common(jpeg, TextureFormat::rgba8_unorm, 1, 1, 4);
    require(std::abs(int(channel<std::uint8_t>(jpeg, 0)) - 64) <= 2
        && channel<std::uint8_t>(jpeg, 3) == 255, "JPEG が正しくデコードされません");

    const auto png16 = read_image(dir / "gray16.png");
    check_common(png16, TextureFormat::rgba16_unorm, 1, 1, 8);
    require(channel<std::uint16_t>(png16, 0) == 32768
        && channel<std::uint16_t>(png16, 1) == 32768
        && channel<std::uint16_t>(png16, 3) == 65535, "PNG16 の画素が違います");

    const auto hdr = read_image(dir / "radiance.hdr");
    check_common(hdr, TextureFormat::rgba32_float, 1, 1, 16);
    require(near(channel<float>(hdr, 0), 1) && near(channel<float>(hdr, 1), .5f)
        && channel<float>(hdr, 3) == 1, "HDR の画素が違います");
}

void check_dds(const std::filesystem::path& dir)
{
    const auto data = bytes_from(dir / "bc1_srgb.dds");
    const auto image = read_image(data);
    require(image.format == TextureFormat::bc1_unorm && image.encoding == TextureEncoding::srgb,
        "DDS の圧縮形式または色空間が失われました");
    require(image.levels.size() == 4, "DDS のMipMapが失われました");
    const std::uint32_t widths[] = {8, 4, 2, 1};
    const std::size_t offsets[] = {0, 32, 40, 48};
    const std::size_t sizes[] = {32, 8, 8, 8};
    for (int i = 0; i < 4; ++i)
    {
        const auto& level = image.levels[i];
        require(level.width == widths[i] && level.height == widths[i]
            && level.offset == offsets[i] && level.row_pitch == (i == 0 ? 16u : 8u)
            && level.size_bytes == sizes[i], "DDS のMipMapレイアウトが違います");
        require(std::to_integer<unsigned char>(image.data[level.offset]) == (i + 1) * 0x11,
            "DDS の圧縮ブロックが変更されました");
    }
    auto truncated = data;
    truncated.pop_back();
    rejects([&] { (void)read_image(truncated); }, "切断されたDDSが受理されました");
}

void check_exr(const std::filesystem::path& dir)
{
    const auto encoded = bytes_from(dir / "rgb_offset.exr");
    const auto image = read_image(encoded);
    check_common(image, TextureFormat::rgba32_float, 2, 2, 32);
    require(near(channel<float>(image, 0), 1.5f) && near(channel<float>(image, 1), .5f)
        && near(channel<float>(image, 2), .75f) && channel<float>(image, 3) == 1,
        "EXR の最初の画素が違います");
    require(near(channel<float>(image, 4), -.25f) && near(channel<float>(image, 5), 2.f)
        && near(channel<float>(image, 6), 0.f), "EXR の負値またはHDR値が失われました");
    require(near(channel<float>(image, 8), .0625f), "EXR のdataWindowまたは行順が違います");
}
}

int main(int argc, char** argv)
try
{
    require(argc == 2, "テスト画像ディレクトリを指定してください");
    const std::filesystem::path dir(argv[1]);
    check_png_jpeg_hdr(dir);
    check_dds(dir);
    check_exr(dir);
    rejects([] { (void)read_image(std::span<const std::byte>{}); }, "空入力が受理されました");
    rejects([&] { (void)read_image(dir / "missing.png"); }, "存在しない画像が受理されました");
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
