#pragma once

#include <renderer/scene/material.hpp>

struct aiMaterial;
struct aiScene;

namespace renderer::mesh_io::detail
{

[[nodiscard]] scene::Material read_material(
    const aiScene& imported,
    const aiMaterial& source,
    const std::filesystem::path& source_file
);

} // namespace renderer::mesh_io::detail