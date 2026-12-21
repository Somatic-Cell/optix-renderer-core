#include <renderer/optix_scene/surface_tables.hpp>
#include <renderer/scene/texture_path.hpp>

#include <array>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace renderer::optix_scene
{
namespace
{
using cuda_render_math::vec2f;
using cuda_render_math::vec4f;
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
    return {ref.channel, map.channels};
}

// 同じ画像を色，法線，単独のスカラーとして使う材質が出揃ってから，
// 独立した 2 画像を一組にできるか決める．配置数に比例する表は作らない．
struct ScalarPair
{
    std::filesystem::path metallic, roughness;
    const scene::TextureReference& m;
    const scene::TextureReference& r;
    std::uint32_t slot;
};

void bind_pairs(std::span<const ScalarPair> pairs, std::span<MaterialData> materials,
    texture::TextureCache& cache)
{
    // 別の組でも使う原画像を複製しない．同じ組の再利用は許可する．
    std::map<std::filesystem::path, const ScalarPair*> owner;
    for (const auto& pair : pairs)
    {
        for (const auto* path : {&pair.metallic, &pair.roughness})
        {
            auto& first = owner.try_emplace(*path, &pair).first->second;
            if (first && (first->metallic != pair.metallic || first->roughness != pair.roughness
                || first->m.channel != pair.m.channel || first->r.channel != pair.r.channel))
                first = nullptr;
        }
    }
    for (const auto& pair : pairs)
    {
        const auto [m, r] = owner.at(pair.metallic) && owner.at(pair.roughness)
            ? cache.load_data_pair(pair.metallic, static_cast<unsigned int>(pair.m.channel),
                                   pair.roughness, static_cast<unsigned int>(pair.r.channel))
            : std::array{cache.load(pair.metallic, Usage::data), cache.load(pair.roughness, Usage::data)};
        auto& result = materials[pair.slot];
        result.metallic_texture = m.handle;
        result.roughness_texture = r.handle;
        result.shared_metallic_roughness = m.handle == r.handle;
        result.metallic_channel = result.shared_metallic_roughness
            ? ScalarChannel{scene::TextureChannel::red, 2} : scalar_channel(pair.m, m);
        result.roughness_channel = result.shared_metallic_roughness
            ? ScalarChannel{scene::TextureChannel::green, 2} : scalar_channel(pair.r, r);
    }
}

MaterialData prepare_material(const scene::Material& material, std::uint32_t index,
    texture::TextureCache& cache, std::uint32_t slot, std::vector<ScalarPair>& pairs)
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
    if (const auto* error = material.model_error())
        throw std::invalid_argument("Material '" + material.name + "': " + error);
    if (material.mirror)
        result.model = scene::MaterialModel::mirror;
    else if (material.eon_roughness)
    {
        // EON は等方性．既存の粗さ領域を使い，GGX の α への変換は行わない．
        result.model = scene::MaterialModel::eon;
        result.roughness = {*material.eon_roughness, *material.eon_roughness};
    }
    else if (material.metallic_roughness)
    {
        const auto& mr = *material.metallic_roughness;
        result.model = scene::MaterialModel::metallic_roughness;
        result.metallic = mr.metallic;
        result.roughness = {mr.roughness, mr.roughness_y.value_or(mr.roughness)};
    }

    // 明示的な材質変換では基底色のパスを解決済み．
    if (!material.base_color_texture.empty())
        bind_base_color(result, cache.load(material.base_color_texture, Usage::color));

    const scene::TextureReference* metallic = nullptr;
    const scene::TextureReference* roughness = nullptr;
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
            if (material.normal_scale == 0.0f) break;
            const auto map = load(result.normal_texture, Usage::data);
            if (map.channels < 2)
                throw std::invalid_argument("Normal map requires at least two channels: " + ref.source);
            result.normal_texture = map.handle;
            if (map.channels == 2)
                result.normal_encoding = map.signed_normalized ? NormalEncoding::rg_snorm : NormalEncoding::rg_unorm;
            break;
        }
        case TextureSemantic::metallic:
        case TextureSemantic::roughness:
        {
            if (material.mirror || material.eon_roughness)
                throw std::invalid_argument("Mirror and EON cannot use metallic-roughness maps: " + material.name);
            auto& input = ref.semantic == TextureSemantic::metallic ? metallic : roughness;
            if (input)
                throw std::invalid_argument("Multiple textures for the same input: " + ref.source);
            input = &ref;
            result.model = scene::MaterialModel::metallic_roughness;
            break;
        }
        default:
            throw std::invalid_argument("Unsupported material texture: " + ref.source);
        }
    }

    if (!metallic && !roughness) return result;
    if (metallic && !material.metallic_roughness) result.metallic = 1.0f;
    const auto path = [&](const scene::TextureReference* ref) {
        return ref ? std::filesystem::absolute(scene::external_texture_path(material, *ref)).lexically_normal()
                   : std::filesystem::path{};
    };
    const auto m = path(metallic);
    const auto r = path(roughness);
    if (metallic && roughness && m != r)
    {
        pairs.push_back({m, r, *metallic, *roughness, slot});
        return result;
    }

    // 既存の ORM などは元のチャネル配置のまま一度だけ取得する．
    const auto map = cache.load(metallic ? m : r, Usage::data);
    if (metallic)
    {
        result.metallic_texture = map.handle;
        result.metallic_channel = scalar_channel(*metallic, map);
    }
    if (roughness)
    {
        result.roughness_texture = map.handle;
        result.roughness_channel = scalar_channel(*roughness, map);
    }
    result.shared_metallic_roughness = metallic && roughness;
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
    std::vector<const vec4f*> tangents;
    std::size_t uv_bytes = 0;
    std::size_t tangent_bytes = 0;

    if (mode == SurfaceUpload::with_materials)
    {
        // 名前による上書きやプレビュー変換で未使用になった元材質は転送しない．
        constexpr auto unused = (std::numeric_limits<std::uint32_t>::max)();
        remap.resize(scene.materials.size(), unused);
        textures_.emplace(stream.context());
        std::vector<ScalarPair> pairs;
        for (const auto& instance : instances)
        {
            const auto source = instance.material_index;
            auto& slot = remap[source];
            if (slot == unused)
            {
                slot = static_cast<std::uint32_t>(materials.size());
                materials.push_back(prepare_material(scene.materials[source], source, *textures_, slot, pairs));
            }
        }
        bind_pairs(pairs, materials, *textures_);

        for (const auto& instance : instances)
        {
            const auto& material = materials[remap[instance.material_index]];
            const auto index = instance.mesh_index;
            const auto& mesh = scene.geometry.meshes[index];
            if (uses_uv(material) && (texcoords.empty() || !texcoords[index]))
            {
                if (texcoords.empty()) texcoords.resize(meshes.size());
                const auto uv = std::span(mesh.texcoords);
                if (uv.size() != meshes[index].vertex_count)
                    throw std::invalid_argument("Textured mesh requires UV0: " + instance.name);
                texcoords[index] = uv.data();
                uv_bytes += uv.size_bytes();
            }

            // 同じメッシュの後続の配置で初めて法線マップを使うことがある．
            if (!material.normal_texture && material.roughness.x == material.roughness.y) continue;
            if (tangents.empty()) tangents.resize(meshes.size());
            if (tangents[index]) continue;
            const auto t = std::span(mesh.tangents);
            if (t.size() != meshes[index].vertex_count)
                throw std::invalid_argument("Material requires vertex tangents: " + instance.name);
            tangents[index] = t.data();
            tangent_bytes += t.size_bytes();
        }
    }

    // 材質表と接線本体を 16 バイト境界に置き，すべての表と属性を一度に転送する．
    static_assert(sizeof(std::uint64_t) == sizeof(CUtexObject));
    static_assert(sizeof(MaterialData) % 16 == 0 && sizeof(vec4f) == 16);
    static_assert(sizeof(vec4f) % alignof(TriangleMeshView) == 0);
    static_assert(sizeof(TriangleMeshView) % alignof(const vec2f*) == 0);
    static_assert(sizeof(const vec2f*) % alignof(const vec4f*) == 0);
    static_assert(sizeof(const vec4f*) % alignof(InstanceData) == 0);
    static_assert(sizeof(InstanceData) % alignof(vec2f) == 0);
    static_assert(std::is_trivially_copyable_v<InstanceData>);

    const auto tangent_offset = std::span(materials).size_bytes();
    const auto mesh_offset = tangent_offset + tangent_bytes;
    const auto uv_table_offset = mesh_offset + meshes.size_bytes();
    const auto tangent_table_offset = uv_table_offset + std::span(texcoords).size_bytes();
    const auto instance_offset = tangent_table_offset + std::span(tangents).size_bytes();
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
        const auto material = remap.empty() ? input.material_index : remap[input.material_index];
        float normal_y_sign = 1.0f;
        if (!remap.empty() && materials[material].normal_texture)
        {
            // 行列式が float の表現範囲を超えても，符号を CPU で一度だけ求める．
            const auto linear = cuda_render_math::matrix_cast<double>(input.object_to_world.linear);
            const bool mirrored = cuda_render_math::determinant(linear) < 0;
            normal_y_sign = mirrored != input.flip_normal_y ? -1.0f : 1.0f;
        }
        const InstanceData instance{
            input.object_to_world,
            cuda_render_math::inverse(input.object_to_world),
            input.mesh_index,
            material,
            normal_y_sign
        };
        std::memcpy(dest + instance_offset + i * sizeof(InstanceData), &instance, sizeof(instance));
    }

    // 必要な属性だけを詰め，メッシュごとの参照をデバイスアドレスに置き換える．
    const auto pack = [&]<class T>(std::vector<const T*>& table, std::size_t table_offset,
        std::size_t offset) -> const T* const*
    {
        if (table.empty()) return nullptr;
        for (std::size_t i = 0; i < table.size(); ++i)
        {
            if (!table[i]) continue;
            const auto size = sizeof(T) * meshes[i].vertex_count;
            std::memcpy(dest + offset, table[i], size);
            table[i] = reinterpret_cast<const T*>(address + offset);
            offset += size;
        }
        std::memcpy(dest + table_offset, table.data(), std::span(table).size_bytes());
        return reinterpret_cast<const T* const*>(address + table_offset);
    };

    view_ = {
        reinterpret_cast<const TriangleMeshView*>(address + mesh_offset),
        reinterpret_cast<const InstanceData*>(address + instance_offset),
        materials.empty() ? nullptr : reinterpret_cast<const MaterialData*>(address),
        pack(texcoords, uv_table_offset, uv_offset),
        pack(tangents, tangent_table_offset, tangent_offset)
    };
    cuda_driver_wrapper::copy_host_to_device_async(device_.view(), upload_.view(), stream);
}
} // namespace renderer::optix_scene