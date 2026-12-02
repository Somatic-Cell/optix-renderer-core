#pragma once

#include <cuda_render_math/vector.hpp>

namespace renderer
{

struct Ray
{
    cuda_render_math::vec3f origin;
    cuda_render_math::vec3f direction;
};

} // namespace renderer