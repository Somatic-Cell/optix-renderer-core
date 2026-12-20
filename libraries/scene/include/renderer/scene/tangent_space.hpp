#pragma once

#include <renderer/scene/scene.hpp>

namespace renderer::scene
{
// 材質の上書きと validate_scene の後，頂点配列や GAS の構築前に呼ぶ
// 接空間法線マップまたは異方性を使う配置のメッシュだけを処理する．既存の接線は保持する
// 接線が不連続な境界では頂点を分割するが，面番号と各面の頂点順は変えない
void prepare_tangents(Scene& scene);
} // namespace renderer::scene