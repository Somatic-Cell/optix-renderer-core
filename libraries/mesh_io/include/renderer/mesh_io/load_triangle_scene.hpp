#pragma once 

#include <renderer/scene/triangle_scene.hpp>

#include <filesystem>

namespace renderer::mesh_io
{
// 同じメッシュを参照するノードは形状を共有し，各ノードの初期配置をインスタンスとして返す
[[nodiscard]] scene::TriangleScene load_triangle_scene(const std::filesystem::path& path);
} // namespace renderer::mesh_io
