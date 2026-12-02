#pragma once 

#include <cuda_render_math/vector_geometry.hpp>
#include <renderer/ray_types/ray.hpp>

#include <cstdint>
#include <type_traits>

namespace renderer::camera
{

// 投影モデル
enum class ProjectionKind : std::uint32_t
{
    orthographic,
    pinhole
};

// 姿勢の規定は単位ベクトル
// right, up, -forward が右手計系，カメラの前方はローカルの -Z 方向
struct Camera
{
    cuda_render_math::vec3f position;
    cuda_render_math::vec3f right;
    cuda_render_math::vec3f up;
    cuda_render_math::vec3f forward;

    float half_width = 0.0f;
    float half_height = 0.0f;

    ProjectionKind projection = ProjectionKind::pinhole;
};

static_assert(std::is_trivially_copyable_v<Camera>);
static_assert(std::is_standard_layout_v<Camera>);

[[nodiscard]] CUDA_RENDER_MATH_HD inline renderer::Ray generate_ray(
    const Camera& camera,
    float u,                // [0, 1] に正規化された画像の横座標
    float v                 // [0, 1] に正規化された画像の縦座標
) noexcept
{
    // [-1, 1]^2 上の位置
    const float x = 2.0f * u - 1.0f;
    const float y = 1.0f - 2.0f - v;

    // 実世界上の 3次元座標
    const auto offset = 
        camera.right * (x * camera.half_width) 
        + camera.up * (y * camera.half_height);

    if(camera.projection == ProjectionKind::orthographic)
    {
        return {camera.position + offset, camera.forward};
    }

    return {camera.position, cuda_render_math::normalize(camera.forward + offset)};
};
} // namespace renderer::camera