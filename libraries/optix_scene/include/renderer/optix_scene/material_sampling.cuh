#pragma once

#include <renderer/optix_scene/surface_tables_view.hpp>
#include <cuda_runtime.h>

namespace renderer::optix_scene::device
{
using cuda_render_math::vec2f;

// 画像の行順に合わせた UV0．同じ交点のすべてのマップで共有する
[[nodiscard]] __device__ inline vec2f texture_coordinates(
    const SurfaceTablesView& tables, unsigned int mesh_index, unsigned int primitive, float2 bary)
{
    const auto* face = tables.meshes[mesh_index].vertex_indices + 3ull * primitive;
    const auto* coords = tables.texcoords[mesh_index];
    const auto uv = coords[face[0]] * (1.0f - bary.x - bary.y)
        + coords[face[1]] * bary.x + coords[face[2]] * bary.y;
    return {uv.x, 1.0f - uv.y};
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

// x は metallic，y は roughness．GGX 等へのパラメータへの変換はここでは行わない
[[nodiscard]] __device__ inline vec2f metallic_roughness(const MaterialData& m, vec2f uv, float lod)
{
    using namespace detail;
    vec2f result{m.metallic, m.roughness};
    if (m.metallic_texture)
    {
        const auto t = scalar_texel(m.metallic_texture, m.metallic_channel.width, uv, lod);
        result.x *= component(t, m.metallic_channel.component);
        if (m.shared_metallic_roughness)
        {
            result.y *= component(t, m.roughness_channel.component);
            return result;
        }
    }
    if (m.roughness_texture)
    {
        const auto t = scalar_texel(m.roughness_texture, m.roughness_channel.width, uv, lod);
        result.y *= component(t, m.roughness_channel.component);
    }
    return result;
}
} // namespace renderer::optix_scene::device
