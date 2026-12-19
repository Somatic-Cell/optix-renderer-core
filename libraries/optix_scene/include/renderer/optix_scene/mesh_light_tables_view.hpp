#pragma once

#include <renderer/emitter/sampling/alias_table.hpp>

namespace renderer::optix_scene
{
struct MeshLightData
{
    const emitter::AliasEntry* triangles{};
    const float* area_pdfs{};
    std::uint32_t triangle_count{};
    std::uint32_t instance_index{};
};

struct MeshLightTablesView
{
    const MeshLightData* lights{};
    std::uint32_t count{};
};

// 面積測度の密度．光源の選択確率は含めない
[[nodiscard]] CUDA_RENDER_MATH_HD inline 
float pdf_area(
    const MeshLightData& light,
    std::uint32_t primitive
) noexcept
{
    return light.area_pdfs[primitive];
}
} // namespace renderer::optix_scene
