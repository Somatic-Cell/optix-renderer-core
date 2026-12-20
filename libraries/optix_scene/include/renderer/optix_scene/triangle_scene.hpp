#pragma once

#include <renderer/optix_scene/triangle_mesh_view.hpp>
#include <renderer/optix_backend/device_context.hpp>
#include <renderer/scene/triangle_scene.hpp>
#include <cuda_driver_wrapper/event.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <cstddef>
#include <functional>
#include <memory>
#include <span>

namespace renderer::optix_scene
{

// 静的な三角形メッシュの GPU 配列，メッシュごとの GAS，シーンの IAS を所有する．
class TriangleScene final
{
public:
    // stream に転送と構築を投入する．戻った時点で入力のシーンは破棄できる．
    // 配置 i の instanceId は i，sbtOffset は mesh_index * hit_records_per_mesh．
    TriangleScene(const scene::TriangleScene& source, const optix_backend::DeviceContext& context,
        const cuda_driver_wrapper::Stream& stream, unsigned int hit_records_per_mesh = 1);

    // 同じ GAS を異なる hitgroup で使う場合，配置ごとの sbtOffset を構築時に決める
    using InstanceSbtOffset = std::function<std::size_t(const scene::MeshInstance&)>;
    TriangleScene(const scene::TriangleScene& source, const optix_backend::DeviceContext& context,
        const cuda_driver_wrapper::Stream& stream, const InstanceSbtOffset& sbt_offset);

    // 呼び出し側は，シーンを使うすべての描画・計算の完了後，context より先にこのオブジェクトを破棄する．
    ~TriangleScene() noexcept;

    TriangleScene(const TriangleScene&) = delete;
    TriangleScene& operator=(const TriangleScene&) = delete;
    TriangleScene(TriangleScene&&) = delete;
    TriangleScene& operator=(TriangleScene&&) = delete;

    [[nodiscard]] OptixTraversableHandle handle() const noexcept;
    // CPU 側の配列．メッシュ番号を添字にして各デバイス配列のアドレスと要素数を取得する．
    [[nodiscard]] std::span<const TriangleMeshView> meshes() const noexcept;
    // 別のストリームでシーンを使うときは，そのストリームをこのイベントに依存させる．
    [[nodiscard]] const cuda_driver_wrapper::Event& ready_event() const noexcept;
    // 構築の完了を待ち，一時バッファだけを解放する．描画中にも呼べる．
    void release_build_inputs();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace renderer::optix_scene
