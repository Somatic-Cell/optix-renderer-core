#include <renderer/optix_scene/material_sampling.cuh>

extern "C" __global__ void sample_materials(renderer::optix_scene::SurfaceTablesView tables, float* output)
{
    using namespace renderer::optix_scene;
    for (unsigned int i = 0; i < 2; ++i)
    {
        const auto& instance = tables.instances[i];
        const auto& m = tables.materials[instance.material_index];
        const auto uv = device::texture_coordinates(tables, instance.mesh_index, 0, {0.25f, 0.25f});
        const auto color = device::base_color(m, uv, 0.0f);
        const auto mr = device::metallic_roughness(m, uv, 0.0f);
        output[0] = color.x;
        output[1] = color.w;
        output[2] = mr.metallic;
        output[3] = mr.roughness.x;
        output[4] = m.shared_metallic_roughness ? 1.0f : 0.0f;
        output[5] = static_cast<float>(m.source_index);
        const auto* tangents = tables.tangents ? tables.tangents[instance.mesh_index] : nullptr;
        output[6] = m.normal_texture && tangents ? tangents[0].x : 0.0f;
        output[7] = m.normal_texture && tangents ? tangents[0].w : 0.0f;
        output[8] = mr.roughness.y;
        output[9] = m.model == renderer::scene::MaterialModel::metallic_roughness ? 1.0f : 0.0f;
        output += 10;
    }
}
