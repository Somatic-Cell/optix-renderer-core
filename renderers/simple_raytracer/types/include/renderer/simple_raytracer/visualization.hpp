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
    direct_lighting
};

} // namespace renderer::simple_raytracer
