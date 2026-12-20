#include <renderer/optix_scene/surface_tables.hpp>
#include <renderer/scene/texture_path.hpp>

#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace renderer::optix_scene
{
namespace
{
using cuda_render_math::vec2f;
using scene::TextureSemantic;
using texture::Usage;

void bind_base_color(MaterialData& result, texture::TextureView map)
{
    if (map.channels < 3)
        throw std::invalid_argument("Base color requires an RGB or RGBA texture");
    result.base_color_texture = map.handle;
    result.base_color_has_alpha = map.channels == 4;
}

ScalarChannel scalar_channel(const scene::TextureReference& ref, texture::TextureView map)
{
    if (static_cast<unsigned int>(ref.channel) >= map.channels)
        throw std::invalid_argument("Missing scalar texture channel: " + ref.source);
    return {ref.channel, static_cast<std::uint8_t>(map.channels)};
}

MaterialData prepare_material(const scene::Material& material, std::uint32_t index,
    texture::TextureCache& cache)
{
    MaterialData result{};
    result.source_index = index;
    result.reflectance = material.reflectance;
    result.emission = {material.emission, material.two_sided_emission};
    result.normal_scale = material.normal_scale;
    result.alpha = material.alpha;
    result.alpha_cutoff = material.alpha_cutoff;
    result.alpha_mode = material.alpha_mode;
    result.double_sided = material.double_sided;
    if (material.metallic_roughness)
    {
        result.has_metallic_roughness = true;
        result.metallic = material.metallic_roughness->metallic;
        result.roughness = material.metallic_roughness->roughness;
    }

    // 明示的な Lambert プレビューでは変換済みの基底色だけが渡される．
    if (!material.base_color_texture.empty())
        bind_base_color(result, cache.load(material.base_color_texture, Usage::color));

    for (const auto& ref : material.textures)
    {
        const auto load = [&](std::uint64_t bound, Usage usage)
        {
            if (bound != 0)
                throw std::invalid_argument("Multiple textures for the same input: " + ref.source);
            return cache.load(scene::external_texture_path(material, ref), usage);
        };

        switch (ref.semantic)
        {
        case TextureSemantic::base_color:
            bind_base_color(result, load(result.base_color_texture, Usage::color));
            break;
        case TextureSemantic::normal:
        {
            const auto map = load(result.normal_texture, Usage::data);
            if (map.channels < 2)
                throw std::invalid_argument("Normal map requires at least two channels: " + ref.source);
            result.normal_texture = map.handle;
            if (map.channels == 2)
                result.normal_encoding = map.signed_normalized ? NormalEncoding::rg_snorm : NormalEncoding::rg_unorm;
            break;
        }
        case TextureSemantic::metallic:
        {
            const auto map = load(result.metallic_texture, Usage::data);
            result.metallic_texture = map.handle;
            result.metallic_channel = scalar_channel(ref, map);
            if (!material.metallic_roughness) result.metallic = 1.0f;
            result.has_metallic_roughness = true;
            break;
        }
        case TextureSemantic::roughness:
        {
            const auto map = load(result.roughness_texture, Usage::data);
            result.roughness_texture = map.handle;
            result.roughness_channel = scalar_channel(ref, map);
            result.has_metallic_roughness = true;
            break;
        }
        default:
            throw std::invalid_argument("Unsupported material texture: " + ref.source);
        }
    }

    // ここまでの参照はすべて同じ UV0．サンプラも同一なら一度のフェッチで両成分を得る
    result.shared_metallic_roughness = result.metallic_texture != 0
        && result.metallic_texture == result.roughness_texture;
    return result;
}

bool uses_uv(const MaterialData& m)
{
    return m.base_color_texture || m.normal_texture || m.metallic_texture || m.roughness_texture;
}
} // namespace

void SurfaceTables::upload(
    const scene::Scene& scene,
    std::span<const TriangleMeshView> meshes,
    const cuda_driver_wrapper::Stream& stream,
    SurfaceUpload mode
)
{
    if (!device_.empty())
        throw std::logic_error("Surface tables were already uploaded");
    if (meshes.size() != scene.geometry.meshes.size())
        throw std::invalid_argument("Device mesh descriptors do not match the CPU scene");

    const auto& instances = scene.geometry.instances;
    std::vector<std::uint32_t> remap;
    std::vector<MaterialData> materials;
    std::vector<const vec2f*> texcoords;
    std::size_t uv_bytes = 0;

    if (mode == SurfaceUpload::with_materials)
    {
        // 名前による上書きやプレビュー変換で未使用になった元材質は転送しない．
        constexpr auto unused = (std::numeric_limits<std::uint32_t>::max)();
        remap.resize(scene.materials.size(), unused);
        textures_.emplace(stream.context());
        for (const auto& instance : instances)
        {
            const auto source = instance.material_index;
            auto& slot = remap[source];
            if (slot == unused)
            {
                slot = static_cast<std::uint32_t>(materials.size());
                materials.push_back(prepare_material(scene.materials[source], source, *textures_));
            }

            if (!uses_uv(materials[slot])) continue;
            if (texcoords.empty()) texcoords.resize(meshes.size());
            const auto index = instance.mesh_index;
            if (texcoords[index]) continue;

            const auto uv = std::span(scene.geometry.meshes[index].texcoords);
            if (uv.empty())
                throw std::invalid_argument("Textured mesh requires UV0: " + instance.name);
            texcoords[index] = uv.data();
            uv_bytes += uv.size_bytes();
        }
    }

    // 16 バイト境界を要する材質表を先頭に置く．各表と UV 本体は一度に転送する．
    static_assert(sizeof(std::uint64_t) == sizeof(CUtexObject));
    static_assert(sizeof(MaterialData) % alignof(TriangleMeshView) == 0);
    static_assert(sizeof(TriangleMeshView) % alignof(const vec2f*) == 0);
    static_assert(sizeof(const vec2f*) % alignof(InstanceData) == 0);
    static_assert(sizeof(InstanceData) % alignof(vec2f) == 0);
    static_assert(std::is_trivially_copyable_v<InstanceData>);

    const auto mesh_offset = std::span(materials).size_bytes();
    const auto uv_table_offset = mesh_offset + meshes.size_bytes();
    const auto instance_offset = uv_table_offset + std::span(texcoords).size_bytes();
    const auto uv_offset = instance_offset + instances.size() * sizeof(InstanceData);
    const auto bytes = uv_offset + uv_bytes;

    device_ = cuda_driver_wrapper::DeviceBuffer(stream.context(), bytes);
    upload_ = cuda_driver_wrapper::PinnedHostBuffer(stream.context(), bytes);
    auto* dest = upload_.bytes().data();
    const auto address = device_.device_ptr();
    if (!materials.empty())
        std::memcpy(dest, materials.data(), std::span(materials).size_bytes());
    if (!meshes.empty())
        std::memcpy(dest + mesh_offset, meshes.data(), meshes.size_bytes());

    // 配置数に比例する中間配列を作らず，転送用バッファに直接書き込む．
    for (std::size_t i = 0; i < instances.size(); ++i)
    {
        const auto& input = instances[i];
        const InstanceData instance{
            input.object_to_world,
            cuda_render_math::inverse(input.object_to_world),
            input.mesh_index,
            remap.empty() ? input.material_index : remap[input.material_index]
        };
        std::memcpy(dest + instance_offset + i * sizeof(InstanceData), &instance, sizeof(instance));
    }

    if (!texcoords.empty())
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
        std::memcpy(dest + uv_table_offset, texcoords.data(), std::span(texcoords).size_bytes());
    }

    view_ = {
        reinterpret_cast<const TriangleMeshView*>(address + mesh_offset),
        reinterpret_cast<const InstanceData*>(address + instance_offset),
        materials.empty() ? nullptr : reinterpret_cast<const MaterialData*>(address),
        texcoords.empty() ? nullptr : reinterpret_cast<const vec2f* const*>(address + uv_table_offset)
    };
    cuda_driver_wrapper::copy_host_to_device_async(device_.view(), upload_.view(), stream);
}
} // namespace renderer::optix_scene