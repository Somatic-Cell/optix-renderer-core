#pragma once

#include <cuda_render_math/vector.hpp>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace renderer::scene
{

struct TextureReference
{
    std::string semantic;
    std::string source;
    std::uint32_t uv_set{};
};

struct Material
{
    std::string name{};
    cuda_render_math::vec3f reflectance{0.8f, 0.8f, 0.8f};
    cuda_render_math::vec3f emission{};
    bool two_sided_emission = false;

    bool requires_override = false;
    std::string import_diagnostic{};
    
    std::vector<TextureReference> textures;
    std::filesystem::path source_file{};
};

} // namespace renderer::scene
