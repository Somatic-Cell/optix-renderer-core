#pragma once

#include "sampling.hpp"
#include <renderer/camera/camera.hpp>
#include <renderer/optix_scene/surface_tables_view.hpp>
#include <optix_types.h>
#include <cstdint>

namespace renderer::eon_path_tracer
{
// Welford 法．m2 は RGB 各成分の偏差平方和の合計．
struct Moments
{
    vec3f mean{};
    float m2{};

    CUDA_RENDER_MATH_HD void add(vec3f value, float inv_count)
    {
        const auto delta = value - mean;
        mean += delta * inv_count;
        m2 += dot(delta, value - mean);
    }
};
struct Pixel
{
    Moments beauty, indirect;
};

struct LaunchParams
{
    Pixel* pixels;
    unsigned width, height;
    OptixTraversableHandle traversable;
    optix_scene::SurfaceTablesView surfaces;
    camera::Camera camera;
    emitter::Rectangle light;
    std::uint64_t seed;
    unsigned max_bounces;
    unsigned first, count;
    Integrator integrator;
    Environment environment;
};
} // namespace renderer::eon_path_tracer
