#pragma once

#include <renderer/polygonal_lighting/sampling_settings.hpp>
#include <renderer/polygonal_lighting/kt_lut.hpp>
#include <renderer/polygonal_lighting/polygon_lights.hpp>
#include <renderer/optix_scene/mesh_light_tables_view.hpp>
#include <renderer/optix_scene/surface_tables_view.hpp>
#include <renderer/camera/camera.hpp>
#include <renderer/image_types/pixel.hpp>
#include <optix_types.h>

namespace renderer::polygonal_lighting
{
// カメラレイのみ．配置の SBT オフセットで MASK の有無を指定する
namespace sbt
{
inline constexpr unsigned int opaque = 0;
inline constexpr unsigned int masked = 1;
}

struct LaunchParams
{
    RGB32f* pixels;
    unsigned int width;
    unsigned int height;
    OptixTraversableHandle traversable;
    camera::Camera camera;
    optix_scene::SurfaceTablesView surfaces;
    optix_scene::MeshLightTablesView lights;
    SamplingSettings sampling;
    PolygonLights polygons;
    GgxDiffuse ggx_diffuse;
    std::uint64_t ltc_matrix;
    std::uint64_t ltc_amplitude;
    RGB32f* history; // ビューワの MC のみ．出力スロットとは別に確保する
    float frame_weight;
    MediumSettings medium;
    detail::KtFit kt;
};
} // namespace renderer::polygonal_lighting