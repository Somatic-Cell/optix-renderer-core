#pragma once

#include <renderer/optix_scene/surface_tables_view.hpp>
#include <renderer/scene/scene.hpp>
#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <span>

namespace renderer::optix_scene
{
// メッシュの頂点バッファを借用し，配置と材質の GPU 表を所有する．
// 転送の完了と利用中の launch の終了は，所有する RenderSession が保証する．
class SurfaceTables final
{
public:
    // 前提: scene::validate_scene() を通過した scene と，そのメッシュ順に対応する view．
    void upload(const scene::Scene& scene, std::span<const TriangleMeshView> meshes,
        const cuda_driver_wrapper::Stream& stream);
    void release_upload() { upload_.close(); }
    [[nodiscard]] SurfaceTablesView view() const noexcept { return view_; }
private:
    cuda_driver_wrapper::DeviceBuffer device_;
    cuda_driver_wrapper::PinnedHostBuffer upload_;
    SurfaceTablesView view_{};
};
} // namespace renderer::optix_scene
