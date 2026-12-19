#pragma once

#include <renderer/simple_raytracer/visualization.hpp>
#include <renderer/simple_raytracer/direct_lighting_settings.hpp>
#include <renderer/optix_scene/surface_tables_view.hpp>
#include <renderer/optix_scene/mesh_light_tables_view.hpp>
#include <renderer/camera/camera.hpp>
#include <renderer/image_types/pixel.hpp>

#include <optix_types.h>

namespace renderer::simple_raytracer
{

// メッシュに対応する hitgroup の SBT レコードに格納する
struct MeshHitData
{
    optix_scene::TriangleMeshView mesh;
};

struct LaunchParams
{
    RGB32f* pixels;
    unsigned int width;
    unsigned int height;
    OptixTraversableHandle traversable;
    camera::Camera camera;
    Visualization visualization;
    optix_scene::SurfaceTablesView surfaces;
    optix_scene::MeshLightTablesView lights;
    DirectLightingSettings direct;
};

} // namespace renderer::simple_raytracer
