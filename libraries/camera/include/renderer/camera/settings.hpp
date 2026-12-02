#pragma once

#include <renderer/camera/camera.hpp>
#include <renderer/image_types/image_layout.hpp>

#include <variant>

namespace renderer::camera
{

struct Pose
{
    cuda_render_math::vec3f position    {0.0f, 0.0f, 2.0f};
    cuda_render_math::vec3f target      {0.0f, 0.0f, 0.0f};
    cuda_render_math::vec3f up          {0.0f, 1.0f, 0.0f};
};

struct Orthographic
{
    float vertical_extent = 2.0f;
};

struct Pinhole
{
    float vertical_fov_degrees = 45.0f;
};

using Projection = std::variant<Orthographic, Pinhole>;

struct Settings
{
    Pose pose;
    Projection projection = Pinhole{};
};

// 呼び出し側は，extent の幅と高さが正であることを保証すること
[[nodiscard]] Camera prepare_camera(const Settings& settings, ImageExtent extent);

} // namespace renderer::camera
