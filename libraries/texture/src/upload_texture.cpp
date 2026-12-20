#include <renderer/texture/upload_texture.hpp>

#include <span>
#include <stdexcept>

namespace renderer::texture
{
namespace cuda = cuda_driver_wrapper;
namespace
{
// 色空間は TextureObject の生成時に選ぶ．同じ画像を色とデータで共有できる
cuda::Array2DDescriptor descriptor(TextureFormat format, const MipLevel& base)
{
    const auto w = base.width;
    const auto h = base.height;
    using F = TextureFormat;
    switch (format)
    {
    case F::rgba8_unorm:   return {w, h, CU_AD_FORMAT_UNSIGNED_INT8, 4};
    case F::rgba16_unorm:  return {w, h, CU_AD_FORMAT_UNSIGNED_INT16, 4};
    case F::rgba16_float:  return {w, h, CU_AD_FORMAT_HALF, 4};
    case F::rgba32_float:  return {w, h, CU_AD_FORMAT_FLOAT, 4};
    case F::bc1_unorm:     return {w, h, CU_AD_FORMAT_BC1_UNORM, 4};
    case F::bc2_unorm:     return {w, h, CU_AD_FORMAT_BC2_UNORM, 4};
    case F::bc3_unorm:     return {w, h, CU_AD_FORMAT_BC3_UNORM, 4};
    case F::bc4_unorm:     return {w, h, CU_AD_FORMAT_BC4_UNORM, 1};
    case F::bc4_snorm:     return {w, h, CU_AD_FORMAT_BC4_SNORM, 1};
    case F::bc5_unorm:     return {w, h, CU_AD_FORMAT_BC5_UNORM, 2};
    case F::bc5_snorm:     return {w, h, CU_AD_FORMAT_BC5_SNORM, 2};
    case F::bc6h_ufloat:   return {w, h, CU_AD_FORMAT_BC6H_UF16, 3};
    case F::bc6h_sfloat:   return {w, h, CU_AD_FORMAT_BC6H_SF16, 3};
    case F::bc7_unorm:     return {w, h, CU_AD_FORMAT_BC7_UNORM, 4};
    }
    throw std::invalid_argument("Unsupported texture format");
}
} // namespace

cuda::MipmappedArray2D upload_texture(CUcontext context, const TextureImage& image)
{
    if (image.levels.empty())
        throw std::invalid_argument("Texture has no mip levels");

    const auto base = descriptor(image.format, image.levels.front());
    if (image.levels.size() > cuda::full_mip_level_count(base.width, base.height))
        throw std::invalid_argument("Too many mip levels for the base dimensions");

    // DDS の各レベルの offset と pitch をそのまま使う．ブロック数の計算は wrapper に任せる
    cuda::MipmappedArray2D result(context, base, static_cast<unsigned int>(image.levels.size()));
    const std::span<const std::byte> data(image.data);
    for (unsigned int i = 0; i < result.level_count(); ++i)
    {
        const auto& src = image.levels[i];
        const auto dst = cuda::get_mip_level(result.view(), i);
        if (src.width != dst.descriptor.width || src.height != dst.descriptor.height)
            throw std::invalid_argument("Unexpected texture mip dimensions");
        if (src.offset > data.size() || src.size_bytes > data.size() - src.offset)
            throw std::invalid_argument("Texture mip lies outside its source buffer");

        cuda::copy_host_to_array(dst, cuda::make_full_array_region(dst),
            data.subspan(src.offset, src.size_bytes), src.row_pitch);
    }
    return result;
}
} // namespace renderer::texture
