#pragma once

#include <renderer/image_types/texture_image.hpp>
#include <cuda_driver_wrapper/mipmapped_array_2d.hpp>

namespace renderer::texture
{
// 1 レベルの画像も同じ API で扱う．格納時には色変換をせず，BC は圧縮したまま転送する
// 戻った時点で入力は破棄できる．呼び出し側は配列の寿命中，context を保持する
[[nodiscard]] cuda_driver_wrapper::MipmappedArray2D upload_texture(
    CUcontext context, const TextureImage& image);
} // namespace renderer::texture
