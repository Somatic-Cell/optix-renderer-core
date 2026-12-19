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
    // 整数 alias が実現する選択 PMF / ワールド面積．光源の選択確率は含めない
    std::vector<float> area_pdfs;
};

// 構造検証済みの Scene から発光する配置を抽出する．BSDF の対応可否は renderer が判定する
// 面積・分布構築は CPU の double で計算し，GPU に渡す密度だけを float に丸める
// 正の密度が float の正規数に収まらない場合は，面を黙って除外せず入力を拒否する
[[nodiscard]] std::vector<PreparedMeshLight> prepare_mesh_lights(const scene::Scene& scene);

} // namespace renderer::emitter
