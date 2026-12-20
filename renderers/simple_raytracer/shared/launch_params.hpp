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

// 各 GAS の SBT インデックスは 0．配置の先頭オフセットとレイ種別の和で選択する．
namespace sbt
{
inline constexpr unsigned int camera = 0;
inline constexpr unsigned int shadow = 1;
inline constexpr unsigned int ray_count = 2;
inline constexpr unsigned int opaque = 0;
inline constexpr unsigned int masked = ray_count;
} // namespace sbt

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
