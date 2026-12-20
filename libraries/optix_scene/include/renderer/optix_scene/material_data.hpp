#pragma once

#include <renderer/emitter/diffuse_emission.hpp>
#include <renderer/scene/material_types.hpp>

#include <cstdint>
#include <type_traits>

namespace renderer::optix_scene
{

enum class NormalEncoding : std::uint8_t
{
    rgb,
    rg_unorm,
    rg_snorm
};

struct ScalarChannel
{
    scene::TextureChannel component{};
    std::uint8_t width{}; // テクスチャの有効チャネル数
};

// 1 レコードを 32 バイトずつに分ける．ハンドル 0 はマップなし．
// GPU 上の添字は配置が実際に使う材質だけに振り直し，表示用の元 ID を残す．
struct alignas(16) MaterialData
{
    cuda_render_math::vec3f reflectance{};
    std::uint32_t source_index{};
    emitter::DiffuseEmission emission{};

    std::uint64_t base_color_texture{};
    std::uint64_t normal_texture{};
    float alpha = 1.0f;
    float alpha_cutoff = 0.5f;
    float normal_scale = 1.0f;
    scene::AlphaMode alpha_mode{};
    NormalEncoding normal_encoding{};
    bool double_sided{};
    bool base_color_has_alpha{};

    std::uint64_t metallic_texture{};
    std::uint64_t roughness_texture{};
    float metallic{};
    float roughness = 1.0f;
    ScalarChannel metallic_channel{};
    ScalarChannel roughness_channel{};
    bool shared_metallic_roughness{};
    bool has_metallic_roughness{};
};

static_assert(sizeof(MaterialData) == 96 && std::is_trivially_copyable_v<MaterialData>);
} // namespace renderer::optix_scene