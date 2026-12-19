#pragma once 

#include <cuda_render_math/vector.hpp>
#include <cstdint>

namespace renderer::optix_scene
{
struct TriangleMeshView
{
    const cuda_render_math::vec3f*  positions;
    const std::uint32_t*            vertex_indices;
    const cuda_render_math::vec3f*  geometric_normals;
    std::uint32_t                   vertex_count;
    std::uint32_t                   triangle_count;
    const cuda_render_math::vec3f*  shading_normals{}; // 任意の頂点法線
};

} // namespace renderer::optix_scene
