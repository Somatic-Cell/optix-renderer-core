#pragma once

#include <renderer/emitter/sampling/alias_table.hpp>
#include <renderer/scene/scene.hpp>

#include <cstdint>
#include <vector>

namespace renderer::emitter
{
struct PreparedMeshLight
{
    std::uint32_t instance_index{};
    std::vector<AliasEntry> triangles;
    std::vector<double> areas;
};

// 発光するメッシュを抽出し，三角形選択のためにワールド座標の面積に比例した確率分布を作成
[[nodiscard]] std::vector<PreparedMeshLight> prepare_mesh_lights(const scene::Scene& scene);

void validate_diffuse_scene(const scene::Scene& scene);
} // namespace renderer::emitter