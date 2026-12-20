#pragma once

#include <renderer/optix_scene/surface_tables_view.hpp>
#include <renderer/scene/scene.hpp>
#include <renderer/texture/texture_cache.hpp>
#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <optional>
#include <span>

namespace renderer::optix_scene
{
// 材質を評価できないシーンでも，画像の読み込みなしで形状を可視化できる
enum class SurfaceUpload { geometry_only, with_materials };

// メッシュの頂点バッファを借用し，配置，材質，必要な UV と接線の GPU 表を所有する．
// 法線マップや異方性を使う場合は，GAS の構築前に接線生成と頂点の分割を済ませること．
// 転送の完了と利用中の launch の終了は，所有する RenderSession が保証する
class SurfaceTables final
{
public:
    void upload(
        const scene::Scene& scene,                  // scene::validate_scene() を既にパスしていると想定
        std::span<const TriangleMeshView> meshes,
        const cuda_driver_wrapper::Stream& stream,
        SurfaceUpload mode = SurfaceUpload::with_materials
    );
    void release_upload() { upload_.close(); }
    [[nodiscard]] SurfaceTablesView view() const noexcept { return view_; }
private:
    std::optional<texture::TextureCache> textures_;
    cuda_driver_wrapper::DeviceBuffer device_;
    cuda_driver_wrapper::PinnedHostBuffer upload_;
    SurfaceTablesView view_{};
};
} // namespace renderer::optix_scene