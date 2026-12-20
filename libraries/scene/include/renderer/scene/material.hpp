#pragma once

#include <cuda_render_math/vector.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace renderer::scene
{

enum class TextureSemantic : std::uint8_t
{
    base_color,
    normal,
    normal_camera, // FBX ではバンプマップの場合もあり，接空間法線とは区別する
    metallic,
    roughness,
    opacity,
    emission,
    height,
    other
};

enum class TextureChannel : std::uint8_t
{
    red,
    green,
    blue,
    alpha
};

// 画像そのものではなく，材質からの参照を表す．同じ画像の別チャネルを参照してもよい．
struct TextureReference
{
    TextureSemantic semantic = TextureSemantic::other;
    std::string source;
    std::uint32_t uv_set{};
    TextureChannel channel = TextureChannel::red; // スカラー値にのみ使用
    bool uses_untransformed_repeat_uv = true;
    bool embedded = false;
};

enum class AlphaMode : std::uint8_t
{
    opaque,
    mask,
    blend
};

struct MetallicRoughness
{
    float metallic  = 0.0f;
    float roughness = 1.0f; // マイクロファセット分布のパラメータへの変換は BSDF 側で行う
};

struct Material
{
    std::string name{};
    // Lambert の拡散反射率，または metallic-roughness の基底となる色の係数
    cuda_render_math::vec3f reflectance{0.8f, 0.8f, 0.8f};
    cuda_render_math::vec3f emission{};
    bool two_sided_emission = false;

    bool requires_override = false;
    std::string import_diagnostic{};

    std::vector<TextureReference> textures;
    std::filesystem::path source_file{};

    // Lambert へ明示的に変換した材質の反射率マップ．空なら定数の reflectance のみを使う．
    std::filesystem::path base_color_texture{};

    std::optional<MetallicRoughness> metallic_roughness;
    float normal_scale = 1.0f;
    float alpha = 1.0f;
    float alpha_cutoff = 0.5f;
    AlphaMode alpha_mode = AlphaMode::opaque;
    bool double_sided = false;

    // 現在の Lambert 評価や JSON の上書きで失われるパラメータを検出する．
    [[nodiscard]] bool has_non_lambert_parameters() const noexcept
    {
        return metallic_roughness.has_value() || normal_scale != 1.0f
            || alpha != 1.0f || alpha_cutoff != 0.5f || alpha_mode != AlphaMode::opaque;
    }
};

} // namespace renderer::scene
