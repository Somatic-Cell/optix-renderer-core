#pragma once

#include <cstdint>

namespace renderer::simple_raytracer
{

enum class Visualization : std::uint32_t
{
    mesh_id,
    geometric_normal
};

} // namespace renderer::simple_raytracer
