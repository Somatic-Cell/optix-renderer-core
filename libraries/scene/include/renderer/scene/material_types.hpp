#pragma once

#include <cuda_render_math/vector.hpp>
#include <cstdint>

namespace renderer::scene
{

// GPU での評価に使うモデルの種類．シーン内の材質番号とは独立．
enum class MaterialModel : std::uint8_t
{
    lambert,
    metallic_roughness,
    mirror,
    eon
};

// マップと係数を合成した値．粗さはまだ GGX の α に変換していない．
struct MetallicRoughnessSample
{
    float metallic{};
    cuda_render_math::vec2f roughness{1.0f};
};

enum class TextureChannel : std::uint8_t
{
    red,
    green,
    blue,
    alpha
};

enum class AlphaMode : std::uint8_t
{
    opaque,
    mask,
    blend
};

} // namespace renderer::scene
