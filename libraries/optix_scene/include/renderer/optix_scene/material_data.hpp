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
    // 下位 2 bit に成分番号，残りにフェッチ幅を格納する
    std::uint8_t code{};

    constexpr ScalarChannel() noexcept = default;
    constexpr ScalarChannel(scene::TextureChannel component, unsigned int width) noexcept
        : code(static_cast<std::uint8_t>((width << 2) | static_cast<unsigned int>(component))) {}

    [[nodiscard]] CUDA_RENDER_MATH_HD constexpr unsigned int width() const noexcept { return code >> 2; }
    [[nodiscard]] CUDA_RENDER_MATH_HD constexpr scene::TextureChannel component() const noexcept
    {
        return static_cast<scene::TextureChannel>(code & 3u);
    }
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
    cuda_render_math::vec2f roughness{1.0f};
    ScalarChannel metallic_channel{};
    ScalarChannel roughness_channel{};
    bool shared_metallic_roughness{};
    scene::MaterialModel model{};
};

static_assert(sizeof(MaterialData) == 96 && std::is_trivially_copyable_v<MaterialData>);
} // namespace renderer::optix_scene