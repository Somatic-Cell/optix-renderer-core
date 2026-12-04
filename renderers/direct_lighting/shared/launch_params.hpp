#pragma once

#include <renderer/camera/camera.hpp>
#include <renderer/emitter/rectangle.hpp>
#include <renderer/image_types/pixel.hpp>
#include <optix_types.h>

#include <cstdint>

namespace renderer::direct_lighting
{
// closest-hit が返す位置 3 成分，法線 3 成分，シャドウレイの原点オフセット．
inline constexpr unsigned int surface_payload_values = 7;

struct MeshHitData
{
    const cuda_render_math::vec3f* positions;
    const std::uint32_t* vertex_indices;
    const cuda_render_math::vec3f* geometric_normals;
};

struct LaunchParams
{
    RGB32f* pixels;
    unsigned int width;
    unsigned int height;
    OptixTraversableHandle traversable;
    camera::Camera camera;
    const emitter::Rectangle* lights;
    unsigned int light_count;
    // 光源 i に対応する IAS インスタンスの ID は first_light_instance + i．
    unsigned int first_light_instance;
    cuda_render_math::vec3f reflectance;
    unsigned int light_samples;
    std::uint64_t seed;
    bool shadows;
};
} // namespace renderer::direct_lighting
