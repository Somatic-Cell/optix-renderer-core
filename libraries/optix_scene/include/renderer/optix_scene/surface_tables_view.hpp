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
    float                       normal_y_sign = 1.0f; // 配置の鏡映と法線マップの Y 規約を合成した符号
};

struct SurfaceTablesView
{
    const TriangleMeshView*     meshes{};
    const InstanceData*         instances{};
    const MaterialData*         materials{}; // 形状のみのときは nullptr，material_index は元の ID
    const cuda_render_math::vec2f* const* texcoords{}; // マップを使うメッシュの UV0
    const cuda_render_math::vec4f* const* tangents{};  // 法線マップや異方性を使うメッシュの接線と符号
};
} // namespace renderer::optix_scene