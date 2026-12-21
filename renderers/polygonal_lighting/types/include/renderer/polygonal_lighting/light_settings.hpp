#pragma once

#include <cuda_render_math/vector.hpp>
#include <cstdint>
#include <string>
#include <vector>

namespace renderer::polygonal_lighting
{
enum class LightShape : std::uint32_t { rectangle, triangle, polygon };

// ワールド座標．矩形の表は half_u × half_v，頂点列の場合は右手系の頂点順で決まる．
struct LightSettings
{
    std::string id;
    LightShape type = LightShape::rectangle;
    cuda_render_math::vec3f center{};
    cuda_render_math::vec3f half_u{};
    cuda_render_math::vec3f half_v{};
    std::vector<cuda_render_math::vec3f> vertices{};
    cuda_render_math::vec3f radiance{};
    bool two_sided = false;
};
} // namespace renderer::polygonal_lighting