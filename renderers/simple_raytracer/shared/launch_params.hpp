#pragma once

#include <renderer/camera/camera.hpp>
#include <renderer/image_types/pixel.hpp>

#include <optix_types.h>

namespace renderer::simple_raytracer
{

struct LaunchParams
{
    RGB32f* pixels;
    unsigned int width;
    unsigned int height;
    OptixTraversableHandle traversable;
    camera::Camera camera;
};

} // namespace renderer::simple_raytracer