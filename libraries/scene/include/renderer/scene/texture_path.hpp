#pragma once

#include <renderer/scene/material.hpp>

#include <stdexcept>

namespace renderer::scene
{
// 現在のサンプラは全用途で UV0，恒等変換，Repeat を使用する．
// 参照を実際に使うときにだけ検査し，形状表示や材質の上書きを妨げない．
[[nodiscard]] inline std::filesystem::path external_texture_path(
    const Material& material, const TextureReference& texture)
{
    const auto& file = texture.source;
    if (texture.embedded || file.empty() || file.starts_with('*') || file.starts_with("data:")
        || file.find("://") != std::string::npos)
        throw std::invalid_argument("Expected an external texture file: " + file);
    if (texture.uv_set != 0 || !texture.uses_untransformed_repeat_uv)
        throw std::invalid_argument("Expected repeat sampling on untransformed UV0: " + file);

    const std::filesystem::path path(std::u8string(file.begin(), file.end()));
    return (material.source_file.parent_path() / path).lexically_normal();
}
} // namespace renderer::scene