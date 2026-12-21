#include "ltc_tables.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace renderer::polygonal_lighting::detail
{
namespace cuda = cuda_driver_wrapper;
namespace
{
// Heitz et al. (2016), Real-Time Polygonal-Light Shading with Linearly Transformed Cosines.
// selfshadow/ltc_code の公開 DDS を行順と半精度のビット列を保って埋め込む．
constexpr std::uint16_t matrix_texels[] = {
#include "../data/ltc/ltc_1.inc"
};
constexpr std::uint16_t amplitude_texels[] = {
#include "../data/ltc/ltc_2.inc"
};

constexpr std::size_t size = 64;
constexpr unsigned int channels = 4;
constexpr cuda::Texture2DDescriptor sampling{
    .address_mode_u = CU_TR_ADDRESS_MODE_CLAMP,
    .address_mode_v = CU_TR_ADDRESS_MODE_CLAMP,
    .filter_mode = CU_TR_FILTER_MODE_LINEAR,
    .normalized_coordinates = true
};

cuda::Array2D upload(CUcontext context,
    std::span<const std::uint16_t, size * size * channels> texels)
{
    cuda::Array2D array(context, {size, size, CU_AD_FORMAT_HALF, channels});
    cuda::copy_host_to_array(array.view(), cuda::make_full_array_region(array.view()),
        std::as_bytes(texels), size * channels * sizeof(std::uint16_t));
    return array;
}
} // namespace

LtcTables::LtcTables(CUcontext context)
    : matrix_data_(upload(context, matrix_texels)),
      amplitude_data_(upload(context, amplitude_texels)),
      matrix_(matrix_data_.view(), sampling),
      amplitude_(amplitude_data_.view(), sampling)
{}
} // namespace renderer::polygonal_lighting::detail