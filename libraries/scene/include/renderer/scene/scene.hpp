#pragma once

#include <renderer/scene/material.hpp>
#include <renderer/scene/triangle_scene.hpp>

#include <limits>
#include <stdexcept>
#include <string>

namespace renderer::scene
{

struct Scene
{
    TriangleScene geometry{};
    std::vector<Material> materials{Material{}};
    std::uint32_t unimported_light_count{};
    bool allow_unimported_lights = false;
};

inline void validate_scene(const Scene& scene)
{
    if (scene.materials.size() >
        (std::numeric_limits<std::uint32_t>::max)())
    {
        throw std::invalid_argument(
            "Scene exceeds the 32-bit index range");
    }

    validate_triangle_scene(scene.geometry);

    for (std::size_t i = 0; i < scene.geometry.instances.size(); ++i)
    {
        if (scene.geometry.instances[i].material_index >=
            scene.materials.size())
        {
            throw std::invalid_argument(
                "instances[" + std::to_string(i)
                + "]: material index is outside the scene");
        }
    }
}

} // namespace renderer::scene