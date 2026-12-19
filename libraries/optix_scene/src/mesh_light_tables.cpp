#include <renderer/optix_scene/mesh_light_tables.hpp>

#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace renderer::optix_scene
{
void MeshLightTables::upload(
    std::span<const emitter::PreparedMeshLight> lights,
    const cuda_driver_wrapper::Stream& stream
)
{
    if (uploaded_)
    {
        throw std::logic_error("Mesh light tables were already uploaded");
    }

    if (!std::in_range<std::uint32_t>(lights.size())) 
    {
        throw std::length_error("Too many mesh lights");
    }

    if (lights.empty()) 
    { 
        uploaded_ = true; 
        return; 
    }

    static_assert(sizeof(MeshLightData) % alignof(emitter::AliasEntry) == 0);
    static_assert(sizeof(emitter::AliasEntry) % alignof(float) == 0);
    static_assert(sizeof(float) % alignof(emitter::AliasEntry) == 0);
    
    std::size_t bytes = lights.size() * sizeof(MeshLightData);
    
    for (const auto& light : lights)
    {
        if (
            light.triangles.size() != light.area_pdfs.size() 
            || light.triangles.empty()
            || !std::in_range<std::uint32_t>(light.triangles.size())
        )
        {
            throw std::invalid_argument("Invalid mesh light distribution");
        }

        bytes += light.triangles.size() * (sizeof(emitter::AliasEntry) + sizeof(float));
    }
    
    device_ = cuda_driver_wrapper::DeviceBuffer(stream.context(), bytes);
    upload_ = cuda_driver_wrapper::PinnedHostBuffer(stream.context(), bytes);
    
    auto* dest = upload_.bytes().data();
    
    std::size_t offset = lights.size() * sizeof(MeshLightData);
    
    for (std::size_t i = 0; i < lights.size(); ++i)
    {
        const auto& light = lights[i];
    
        MeshLightData data{};
    
        data.instance_index = light.instance_index;
        data.triangle_count = static_cast<std::uint32_t>(light.triangles.size());
        data.triangles = reinterpret_cast<const emitter::AliasEntry*>(device_.device_ptr() + offset);
    
        const auto entries = std::span(light.triangles);
        std::memcpy(dest + offset, entries.data(), entries.size_bytes());
    
        offset += entries.size_bytes();
    
        data.area_pdfs = reinterpret_cast<const float*>(device_.device_ptr() + offset);
        const auto pdfs = std::span(light.area_pdfs);
    
        std::memcpy(dest + offset, pdfs.data(), pdfs.size_bytes());
    
        offset += pdfs.size_bytes();
    
        std::memcpy(dest + i * sizeof(data), &data, sizeof(data));
    }
    view_ = {reinterpret_cast<const MeshLightData*>(device_.device_ptr()), static_cast<std::uint32_t>(lights.size())};
    cuda_driver_wrapper::copy_host_to_device_async(device_.view(), upload_.view(), stream);
    uploaded_ = true;
}
} // namespace renderer::optix_scene
