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

    using cuda_render_math::vec2f;
    std::vector<std::uint64_t> handles;
    std::vector<const vec2f*> texcoords;
    std::size_t uv_bytes = 0;

    std::vector<InstanceData> instances;
    instances.reserve(scene.geometry.instances.size());

    for (const auto& instance : scene.geometry.instances)
    {
        instances.push_back({
            instance.object_to_world, 
            cuda_render_math::inverse(instance.object_to_world),
            instance.mesh_index, 
            instance.material_index
        });

        const auto m = instance.material_index;
        const auto& path = scene.materials[m].base_color_texture;
        if (path.empty()) continue;

        if (handles.empty())
        {
            textures_.emplace(stream.context());
            handles.resize(scene.materials.size());
            texcoords.resize(meshes.size());
        }
        if (handles[m] == 0)
        {
            const auto map = textures_->load(path, texture::Usage::color);
            if (map.channels < 3)
                throw std::invalid_argument("Base color requires an RGB or RGBA texture");
            handles[m] = map.handle;
        }

        const auto index = instance.mesh_index;
        if (!texcoords[index])
        {
            const auto uv = std::span(scene.geometry.meshes[index].texcoords);
            if (uv.empty())
                throw std::invalid_argument("Base color requires vertex texture coordinates");
            texcoords[index] = uv.data();
            uv_bytes += uv.size_bytes();
        }
    }

    std::vector<MaterialData> materials;
    materials.reserve(scene.materials.size());
    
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

    // 8 バイト境界を要する表を先頭にまとめ，末尾に使用するメッシュの UV だけを置く．
    static_assert(sizeof(std::uint64_t) == sizeof(CUtexObject));
    static_assert(alignof(MaterialData) >= alignof(vec2f));
    static_assert(sizeof(TriangleMeshView) % alignof(InstanceData) == 0);   
    static_assert(sizeof(InstanceData) % alignof(MaterialData) == 0);
    static_assert(std::is_trivially_copyable_v<InstanceData> && std::is_trivially_copyable_v<MaterialData>);
    
    const auto uv_table_offset = std::span(handles).size_bytes();
    const auto mesh_offset = uv_table_offset + std::span(texcoords).size_bytes();
    const auto instance_offset = mesh_offset + meshes.size_bytes();
    const auto material_offset = instance_offset + std::span(instances).size_bytes();
    const auto uv_offset = material_offset + std::span(materials).size_bytes();
    const auto bytes = uv_offset + uv_bytes;

    device_ = cuda_driver_wrapper::DeviceBuffer(stream.context(), bytes);
    upload_ = cuda_driver_wrapper::PinnedHostBuffer(stream.context(), bytes);
    
    auto* dest = upload_.bytes().data();
    
    const auto address = device_.device_ptr();
    if (!handles.empty())
    {
        auto offset = uv_offset;
        for (std::size_t i = 0; i < texcoords.size(); ++i)
        {
            if (!texcoords[i]) continue;
            const auto size = std::span(scene.geometry.meshes[i].texcoords).size_bytes();
            std::memcpy(dest + offset, texcoords[i], size);
            texcoords[i] = reinterpret_cast<const vec2f*>(address + offset);
            offset += size;
        }
        std::memcpy(dest, handles.data(), std::span(handles).size_bytes());
        std::memcpy(dest + uv_table_offset, texcoords.data(), std::span(texcoords).size_bytes());
    }
    std::memcpy(dest + mesh_offset, meshes.data(), meshes.size_bytes());
    std::memcpy(dest + instance_offset, instances.data(), std::span(instances).size_bytes());
    std::memcpy(dest + material_offset, materials.data(), std::span(materials).size_bytes());
    
    view_ = {
        reinterpret_cast<const TriangleMeshView*>(address + mesh_offset),
        reinterpret_cast<const InstanceData*>(address + instance_offset),
        reinterpret_cast<const MaterialData*>(address + material_offset),
        handles.empty() ? nullptr : reinterpret_cast<const std::uint64_t*>(address),
        texcoords.empty() ? nullptr : reinterpret_cast<const vec2f* const*>(address + uv_table_offset)
    };
    
    cuda_driver_wrapper::copy_host_to_device_async(device_.view(), upload_.view(), stream);
}
} // namespace renderer::optix_scene
