#pragma once

#include <renderer/optix_scene/material_data.hpp>
#include <renderer/optix_scene/triangle_mesh_view.hpp>
#include <cuda_render_math/affine_transform.hpp>

#include <cstdint>

namespace renderer::optix_scene
{

struct InstanceData
{
    cuda_render_math::affine_transform3f object_to_world;
    cuda_render_math::affine_transform3f world_to_object;
    std::uint32_t               mesh_index{};
    std::uint32_t               material_index{};
};

struct SurfaceTablesView
{
    const TriangleMeshView*     meshes{};
    const InstanceData*         instances{};
    const MaterialData*         materials{}; // 形状のみのときは nullptr，material_index は元の ID
    const cuda_render_math::vec2f* const* texcoords{}; // マップを使うメッシュの UV0
};
} // namespace renderer::optix_scene
