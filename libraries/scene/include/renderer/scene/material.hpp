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
    bool is_base_color = false;
    bool uses_untransformed_repeat_uv = true;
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

    // Lambert へ明示的に変換した材質の反射率マップ．空なら定数の reflectance のみを使う
    std::filesystem::path base_color_texture{};
};

} // namespace renderer::scene
