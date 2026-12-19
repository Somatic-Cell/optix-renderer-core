#pragma once

#include <renderer/optix_scene/mesh_light_tables_view.hpp>
#include <renderer/emitter/sampling/mesh_light.hpp>
#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <span>

namespace renderer::optix_scene
{
class MeshLightTables final
{
public:
    // 直接照明を初めて使うときに呼ぶ．ジオメトリの可視化だけなら不要．
    void upload(
        std::span<const emitter::PreparedMeshLight> lights,
        const cuda_driver_wrapper::Stream& stream
    );
    
        void release_upload() 
    { 
        upload_.close(); 
    }
    
    [[nodiscard]] MeshLightTablesView view() const noexcept 
    { 
        return view_; 
    }
    
    [[nodiscard]] std::size_t size_bytes() const noexcept 
    { 
        return device_.size_bytes(); 
    }
    
private:
    cuda_driver_wrapper::DeviceBuffer device_;
    cuda_driver_wrapper::PinnedHostBuffer upload_;
    MeshLightTablesView view_{};
    bool uploaded_ = false;
};
} // namespace renderer::optix_scene
