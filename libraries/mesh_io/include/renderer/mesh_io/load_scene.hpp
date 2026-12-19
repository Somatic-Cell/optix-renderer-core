#pragma once

#include <renderer/scene/scene.hpp>

#include <filesystem>

namespace renderer::mesh_io
{

    // 形状，モデル内の配置，材質，頂点属性を読む．同じメッシュを参照するノードは形状を共有する
// 画像や未対応 BSDF は勝手に定数へ置換せず，Material::requires_override と import_diagnostic に記録する
[[nodiscard]] scene::Scene load_scene(const std::filesystem::path& path);

} // namespace renderer::mesh_io
