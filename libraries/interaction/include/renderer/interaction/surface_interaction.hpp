#pragma once

#include <cuda_render_math/vector.hpp>

namespace renderer::interaction
{
// 位置と単位法線はいずれもワールド座標．幾何法線は面の頂点順で決まり，
// シェーディング法線は BSDF のローカル座標系の z 軸を決める．
struct SurfaceInteraction
{
    cuda_render_math::vec3f position;
    cuda_render_math::vec3f geometric_normal;
    cuda_render_math::vec3f shading_normal;
};
} // namespace renderer::interaction
