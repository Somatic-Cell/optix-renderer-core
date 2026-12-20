#include <renderer/image_io/exr_writer.hpp>
#include <renderer/image_io/image_reader.hpp>

#include <array>
#include <bit>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace
{
namespace fs = std::filesystem;
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template<class Function>
void rejects(Function function)
{
    try { function(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("Invalid input was accepted");
}

void check(const fs::path& path, const std::vector<renderer::RGB32f>& expected)
{
    const auto result = renderer::image_io::read_image(path);
    require(result.format == renderer::TextureFormat::rgba32_float, "Unexpected EXR format");
    require(result.levels.size() == 1 && result.levels[0].width == 2 && result.levels[0].height == 2,
        "Unexpected EXR dimensions");
    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        const float input[3] = {expected[i].r, expected[i].g, expected[i].b};
        for (std::size_t c = 0; c < 3; ++c)
        {
            float value{};
            std::memcpy(&value, result.data.data() + (i * 4 + c) * sizeof(float), sizeof(value));
            require(std::bit_cast<std::uint32_t>(value) == std::bit_cast<std::uint32_t>(input[c]),
                "EXR pixel differs from linear RGB input");
        }
    }
}

void run(const fs::path& dir)
{
    const std::vector<renderer::RGB32f> pixels{
        {-1.0f, 0.5f, 4.0f}, {0.0f, 1.0f, 0.125f},
        {1000.0f, -0.25f, 0.0f}, {0.1f, 0.2f, 0.3f}
    };
    const renderer::HostRGB32fImageView view{2, 2, std::as_bytes(std::span(pixels))};
    const auto target = dir / u8"画像.exr";
    const auto first = renderer::image_io::write_new_exr(target, view);
    const auto second = renderer::image_io::write_new_exr(target, view);
    require(first == target && second == dir / u8"画像_0001.exr", "EXR collision handling failed");
    check(first, pixels);
    check(second, pixels);
    rejects([&] { (void)renderer::image_io::write_new_exr(dir / "missing" / "out.exr", view); });
    rejects([&] { renderer::image_io::validate_exr_dimensions(0, 2); });
    rejects([&] { renderer::image_io::write_exr(dir / "bad.exr",
        renderer::HostRGB32fImageView{2, 2, view.bytes.first(1)}); });
    require(!fs::exists(dir / "bad.exr"), "Invalid input created a file");
}
} // namespace

int main(int argc, char** argv)
try
{
    require(argc == 2, "Expected a test directory");
    const fs::path root(argv[1]);
    fs::create_directories(root);
    for (unsigned i = 0;; ++i)
    {
        const auto dir = root / std::to_string(i);
        if (!fs::create_directory(dir)) continue;
        struct Cleanup
        {
            const fs::path& path;
            ~Cleanup() { std::error_code ignored; fs::remove_all(path, ignored); }
        } cleanup{dir};
        run(dir);
        break;
    }
    std::cout << "New EXR: PASS\n";
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
