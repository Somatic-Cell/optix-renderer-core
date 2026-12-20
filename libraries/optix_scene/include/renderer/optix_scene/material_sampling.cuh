#pragma once

#include <renderer/optix_scene/surface_tables_view.hpp>
#include <renderer/interaction/normal_mapping.hpp>
#include <cuda_runtime.h>

namespace renderer::optix_scene::device
{
using cuda_render_math::vec2f;
using cuda_render_math::vec3f;

// 画像の行順に合わせた UV0．同じ交点のすべてのマップで共有する
[[nodiscard]] __device__ inline vec2f texture_coordinates(
    const vec2f* coords, const std::uint32_t* face, float2 bary)
{
    const auto uv = coords[face[0]] * (1.0f - bary.x - bary.y)
        + coords[face[1]] * bary.x + coords[face[2]] * bary.y;
    return {uv.x, 1.0f - uv.y};
}

[[nodiscard]] __device__ inline vec2f texture_coordinates(
    const SurfaceTablesView& tables, unsigned int mesh_index, unsigned int primitive, float2 bary)
{
    const auto* face = tables.meshes[mesh_index].vertex_indices + 3ull * primitive;
    return texture_coordinates(tables.texcoords[mesh_index], face, bary);
}

// サンプラは常に linear．BC5 は圧縮状態を保ち，補間された XY から Z を復元する．
[[nodiscard]] __device__ inline vec3f tangent_space_normal(const MaterialData& m, vec2f uv, float lod)
{
    if (m.normal_encoding == NormalEncoding::rgb)
    {
        const auto rgb = tex2DLod<float4>(m.normal_texture, uv.x, uv.y, lod);
        return interaction::decode_normal_rgb({rgb.x, rgb.y, rgb.z}, m.normal_scale);
    }
    const auto rg = tex2DLod<float2>(m.normal_texture, uv.x, uv.y, lod);
    const vec2f xy{rg.x, rg.y};
    return interaction::decode_normal_xy(
        m.normal_encoding == NormalEncoding::rg_unorm ? xy * 2.0f - 1.0f : xy, m.normal_scale);
}

// 接線の符号はコーナー間で補間しない．符号が混在する退化面では元の法線を保つ．
[[nodiscard]] __device__ inline cuda_render_math::vec4f world_tangent(const SurfaceTablesView& tables,
    const InstanceData& instance, const std::uint32_t* face, float2 bary)
{
    const auto* tangents = tables.tangents[instance.mesh_index];
    const auto a = tangents[face[0]];
    const auto b = tangents[face[1]];
    const auto c = tangents[face[2]];
    if (a.w != b.w || a.w != c.w || fabsf(a.w) != 1.0f) return {};
    const auto t = vec3f{a} * (1.0f - bary.x - bary.y) + vec3f{b} * bary.x + vec3f{c} * bary.y;
    return cuda_render_math::vec4f{transform_vector(instance.object_to_world, t), a.w};
}

[[nodiscard]] __device__ inline vec3f mapped_normal(const SurfaceTablesView& tables,
    const InstanceData& instance, const std::uint32_t* face, float2 bary,
    vec3f ng, vec3f ns, float orientation, vec3f local)
{
    const auto t = world_tangent(tables, instance, face, bary);
    if (t.w == 0.0f) return ns;
    return interaction::mapped_shading_normal(ng, ns, vec3f{t}, t.w * orientation * instance.normal_y_sign, local);
}

// 色変換はサンプラが行う．アルファには色変換を適用しない
[[nodiscard]] __device__ inline float4 base_color(const MaterialData& m, vec2f uv, float lod)
{
    const auto c = m.reflectance;
    if (!m.base_color_texture) return {c.x, c.y, c.z, m.alpha};
    const auto t = tex2DLod<float4>(m.base_color_texture, uv.x, uv.y, lod);
    return {c.x * t.x, c.y * t.y, c.z * t.z, m.base_color_has_alpha ? m.alpha * t.w : m.alpha};
}

// MASK 用．基底色にアルファがない場合は UV とテクスチャの参照を省く．
[[nodiscard]] __device__ inline bool passes_alpha_mask(const SurfaceTablesView& tables,
    const InstanceData& instance, unsigned int primitive, float2 bary, float lod)
{
    const auto& m = tables.materials[instance.material_index];
    float alpha = m.alpha;
    if (m.base_color_has_alpha)
    {
        const auto uv = texture_coordinates(tables, instance.mesh_index, primitive, bary);
        alpha *= tex2DLod<float4>(m.base_color_texture, uv.x, uv.y, lod).w;
    }
    return alpha >= m.alpha_cutoff;
}

namespace detail
{
// BC4，BC5 はそれぞれ 1，2 成分で取得する．存在しない成分は転送時に検査済み
[[nodiscard]] __device__ inline float4 scalar_texel(
    cudaTextureObject_t handle, unsigned int width, vec2f uv, float lod)
{
    if (width == 1)
        return {tex2DLod<float>(handle, uv.x, uv.y, lod), 0, 0, 0};
    if (width == 2)
    {
        const auto t = tex2DLod<float2>(handle, uv.x, uv.y, lod);
        return {t.x, t.y, 0, 0};
    }
    return tex2DLod<float4>(handle, uv.x, uv.y, lod);
}

[[nodiscard]] __device__ inline float component(float4 t, scene::TextureChannel channel)
{
    using scene::TextureChannel;
    return channel == TextureChannel::red ? t.x : channel == TextureChannel::green ? t.y
        : channel == TextureChannel::blue ? t.z : t.w;
}
} // namespace detail

// 同じマップの 2 成分は 1 回で取得する．粗さマップは接線・従法線の両軸に掛ける．
[[nodiscard]] __device__ inline scene::MetallicRoughnessSample metallic_roughness(
    const MaterialData& m, vec2f uv, float lod)
{
    using namespace detail;
    float metallic = m.metallic;
    vec2f roughness = m.roughness;
    if (m.metallic_texture)
    {
        const auto t = scalar_texel(m.metallic_texture, m.metallic_channel.width(), uv, lod);
        metallic *= component(t, m.metallic_channel.component());
        if (m.shared_metallic_roughness)
            roughness *= component(t, m.roughness_channel.component());
    }
    if (!m.shared_metallic_roughness && m.roughness_texture)
    {
        const auto t = scalar_texel(m.roughness_texture, m.roughness_channel.width(), uv, lod);
        roughness *= component(t, m.roughness_channel.component());
    }
    // SNORM や浮動小数点テクスチャからの入力も物理範囲に収める．
    return {__saturatef(metallic), {__saturatef(roughness.x), __saturatef(roughness.y)}};
}
} // namespace renderer::optix_scene::device