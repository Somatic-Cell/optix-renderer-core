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
};

inline void validate_scene(const Scene& scene)
{
    using namespace cuda_render_math;
    
    if (scene.geometry.meshes.size() > (std::numeric_limits<std::uint32_t>::max)()
        || scene.geometry.instances.size() > (std::numeric_limits<std::uint32_t>::max)()
        || scene.materials.size() > (std::numeric_limits<std::uint32_t>::max)())
    {
        throw std::invalid_argument("Scene exceeds the 32-bit index range");
    }

    for (std::size_t i = 0; i < scene.geometry.meshes.size(); ++i)
    {
        const auto& mesh = scene.geometry.meshes[i];
        const auto prefix = "meshes[" + std::to_string(i) + "]: ";

        if (mesh.positions.empty() || mesh.triangles.empty())
        {
            throw std::invalid_argument(prefix + "expected vertices and triangles");
        }

        if (mesh.positions.size() > (std::numeric_limits<std::uint32_t>::max)()
            || mesh.triangles.size() > (std::numeric_limits<std::uint32_t>::max)())
        {
            throw std::invalid_argument(prefix + "exceeds the 32-bit index range");
        }

        const auto validate_attribute = [&](const auto& values)
        {
            if (!values.empty() && values.size() != mesh.positions.size())
            {
                throw std::invalid_argument(prefix + "vertex attribute count differs from positions");
            }
            for (const auto& value : values)
            {
                if (!is_all_finite(value))
                {
                    throw std::invalid_argument(prefix + "vertex attribute is not finite");
                }
            }
        };

        validate_attribute(mesh.positions);
        validate_attribute(mesh.normals);
        validate_attribute(mesh.texcoords);
        validate_attribute(mesh.tangents);

        for (const auto& face : mesh.triangles)
        {
            for (const auto vertex : face)
            {
                if (vertex >= mesh.positions.size())
                {
                    throw std::invalid_argument(prefix + "triangle index is outside its mesh");
                }
            }
        }
            
    }

    for (std::size_t i = 0; i < scene.geometry.instances.size(); ++i)
    {
        const auto& instance = scene.geometry.instances[i];
        const auto prefix = "instances[" + std::to_string(i) + "]: ";

        if (instance.mesh_index >= scene.geometry.meshes.size())
            throw std::invalid_argument(prefix + "mesh index is outside the scene");
       
        if (instance.material_index >= scene.materials.size())
            throw std::invalid_argument(prefix + "material index is outside the scene");
       
        affine_transform3f inverse;
        if (!try_inverse(instance.object_to_world, inverse))
            throw std::invalid_argument(prefix + "transform cannot be inverted in float precision");
    }
}

} // namespace renderer::scene