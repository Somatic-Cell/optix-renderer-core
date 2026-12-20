#include <renderer/texture/texture_cache.hpp>
#include <renderer/image_io/image_reader.hpp>
#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/error.hpp>

#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

namespace cuda = cuda_driver_wrapper;
namespace texture = renderer::texture;

int main(int argc, char** argv)
{
    try
    {
        if (argc != 2) throw std::invalid_argument("Expected the image_io test data directory");
        const std::filesystem::path dir(argv[1]);
        cuda::initialize_driver();
        cuda::RetainPrimaryContext context(cuda::get_device(0));
        cuda::ScopedCurrentContext current(context.handle());

        // 既存の DDS を使い，末端レベルを含めて圧縮バイトが一致することを確認する．
        const auto image = renderer::image_io::read_image(dir / "bc1_srgb.dds");
        auto array = texture::upload_texture(context.handle(), image);
        if (array.level_count() != image.levels.size() || array.base_descriptor().format != CU_AD_FORMAT_BC1_UNORM)
            throw std::runtime_error("BC storage or mip count changed");
        std::vector<std::byte> bytes(image.data.size());
        for (unsigned int i = 0; i < array.level_count(); ++i)
        {
            const auto src = cuda::get_mip_level(array.view(), i);
            const auto& mip = image.levels[i];
            cuda::copy_array_to_host(std::span{bytes}.subspan(mip.offset, mip.size_bytes),
                mip.row_pitch, src, cuda::make_full_array_region(src));
        }
        if (bytes != image.data) throw std::runtime_error("DDS mip data changed");

        // 同じ画像に対する複数の用途は配列を共有し，色変換だけを切り替える．
        texture::TextureCache cache(context.handle());
        const auto color = cache.load(dir / "rgba.png", texture::Usage::color);
        const auto data = cache.load(dir / "rgba.png", texture::Usage::data);
        if (color.handle != cache.load(dir / "." / "rgba.png", texture::Usage::color).handle)
            throw std::runtime_error("Duplicate texture object");
        CUDA_RESOURCE_DESC a{}, b{};
        CUDA_TEXTURE_DESC s{}, t{};
        cuda::check_cuda(cuTexObjectGetResourceDesc(&a, color.handle), "color resource");
        cuda::check_cuda(cuTexObjectGetResourceDesc(&b, data.handle), "data resource");
        cuda::check_cuda(cuTexObjectGetTextureDesc(&s, color.handle), "color sampler");
        cuda::check_cuda(cuTexObjectGetTextureDesc(&t, data.handle), "data sampler");
        if (a.res.mipmap.hMipmappedArray != b.res.mipmap.hMipmappedArray
            || !(s.flags & CU_TRSF_SRGB) || (t.flags & CU_TRSF_SRGB))
            throw std::runtime_error("Texture sharing or sRGB sampling mismatch");
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
