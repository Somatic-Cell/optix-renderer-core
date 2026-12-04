#pragma once

#include <renderer/simple_raytracer/visualization.hpp>
#include <renderer/camera/camera.hpp>
#include <renderer/image_types/pixel.hpp>

#include <optix_types.h>

namespace renderer::simple_raytracer
{

// メッシュに対応する hitgroup の SBT レコードに格納する
struct MeshHitData
{
    const cuda_render_math::vec3f* geometric_normals;
    std::uint32_t mesh_id;
};

struct LaunchParams
{
    RGB32f* pixels;
    unsigned int width;
    unsigned int height;
    OptixTraversableHandle traversable;
    camera::Camera camera;
    Visualization visualization;
};

} // namespace renderer::simple_raytracer
