#pragma once

#include <cstdint>

namespace renderer::simple_raytracer
{

enum class Visualization : std::uint32_t
{
    mesh_id,
    geometric_normal,
    instance_id,
    material_id,
    shading_normal,
    metallic_roughness, // RGB = 接線方向の粗さ，従法線方向の粗さ，金属度
    direct_lighting
};

} // namespace renderer::simple_raytracer
