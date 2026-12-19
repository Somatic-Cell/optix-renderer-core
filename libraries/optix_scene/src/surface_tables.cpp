#include <renderer/optix_scene/surface_tables.hpp>

#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace renderer::optix_scene
{
void SurfaceTables::upload(
    const scene::Scene& scene, 
    std::span<const TriangleMeshView> meshes,
    const cuda_driver_wrapper::Stream& stream
)
{
    // Scene の構造は呼び出し元のコンストラクタ内で検証済みであることを想定し，ここでは GPU テーブルとの対応を確認する
    if (!device_.empty())
    {
        throw std::logic_error("Surface tables were already uploaded");
    }

    if (meshes.size() != scene.geometry.meshes.size())
    {
        throw std::invalid_argument("Device mesh descriptors do not match the CPU scene");
    }

    std::vector<InstanceData> instances;

    for (const auto& instance : scene.geometry.instances)
    {
        instances.push_back({
            instance.object_to_world, 
            cuda_render_math::inverse(instance.object_to_world),
            instance.mesh_index, 
            instance.material_index
        });
    }

    std::vector<MaterialData> materials;
    
    for (const auto& material : scene.materials)
    {
        materials.push_back({
            material.reflectance, 
            {
                material.emission, 
                material.two_sided_emission
            }
        });
    }

    // 先頭の MeshView はポインタを含む．続く型のアラインメントは 4 byte
    static_assert(sizeof(TriangleMeshView) % alignof(InstanceData) == 0);   
    static_assert(sizeof(InstanceData) % alignof(MaterialData) == 0);
    static_assert(std::is_trivially_copyable_v<InstanceData> && std::is_trivially_copyable_v<MaterialData>);
    
    const auto instance_offset = meshes.size_bytes();
    const auto material_offset = instance_offset + std::span(instances).size_bytes();
    const auto bytes = material_offset + std::span(materials).size_bytes();

    device_ = cuda_driver_wrapper::DeviceBuffer(stream.context(), bytes);
    upload_ = cuda_driver_wrapper::PinnedHostBuffer(stream.context(), bytes);
    
    auto* dest = upload_.bytes().data();
    
    std::memcpy(dest, meshes.data(), meshes.size_bytes());
    std::memcpy(dest + instance_offset, instances.data(), std::span(instances).size_bytes());
    std::memcpy(dest + material_offset, materials.data(), std::span(materials).size_bytes());
    
    const auto address = device_.device_ptr();
    
    view_ = {
        reinterpret_cast<const TriangleMeshView*>(address),
        reinterpret_cast<const InstanceData*>(address + instance_offset),
        reinterpret_cast<const MaterialData*>(address + material_offset)
    };
    
    cuda_driver_wrapper::copy_host_to_device_async(device_.view(), upload_.view(), stream);
}
} // namespace renderer::optix_scene
