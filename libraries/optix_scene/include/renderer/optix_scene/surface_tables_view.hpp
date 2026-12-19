#pragma once

#include <renderer/emitter/diffuse_emission.hpp>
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

struct MaterialData
{
    cuda_render_math::vec3f     reflectance;
    emitter::DiffuseEmission    emission;
};

struct SurfaceTablesView
{
    const TriangleMeshView*     meshes{};
    const InstanceData*         instances{};
    const MaterialData*         materials{};
};
} // namespace renderer::optix_scene
