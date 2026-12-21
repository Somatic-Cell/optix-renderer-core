#pragma once

#include <renderer/scene/material_types.hpp>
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

struct MetallicRoughness
{
    float metallic  = 0.0f;
    // 接線，従法線方向の知覚的粗さ．Y の省略時は両軸で同じ値を使う．
    // 粗さマップは両軸に共通で，分布のパラメータへの変換は BSDF 側で行う．
    float roughness = 1.0f;
    std::optional<float> roughness_y{};

    [[nodiscard]] bool valid() const noexcept
    {
        const auto unit = [](float x) { return x >= 0.0f && x <= 1.0f; };
        return unit(metallic) && unit(roughness) && (!roughness_y || unit(*roughness_y));
    }

    [[nodiscard]] bool anisotropic() const noexcept
    {
        return roughness_y && *roughness_y != roughness;
    }
};

struct Material
{
    std::string name{};
    // Lambert・完全鏡面の反射率，EON の単散乱アルベド，または metallic-roughness の基底となる色の係数
    cuda_render_math::vec3f reflectance{0.8f, 0.8f, 0.8f};
    cuda_render_math::vec3f emission{};
    bool two_sided_emission = false;

    bool requires_override = false;
    std::string import_diagnostic{};

    std::vector<TextureReference> textures;
    std::filesystem::path source_file{};

    // 明示的に変換した材質の基底色マップ．空なら定数の reflectance のみを使う．
    std::filesystem::path base_color_texture{};

    std::optional<MetallicRoughness> metallic_roughness;
    float normal_scale = 1.0f;
    float alpha = 1.0f;
    float alpha_cutoff = 0.5f;
    AlphaMode alpha_mode = AlphaMode::opaque;
    bool double_sided = false;
    bool mirror = false; // 完全鏡面は明示的に選ぶ．粗さ 0 の GGX と区別する

    std::optional<float> eon_roughness{}; // EON の r．0 も有効な指定

    [[nodiscard]] const char* model_error() const noexcept
    {
        if ((mirror && (metallic_roughness || eon_roughness)) || (metallic_roughness && eon_roughness))
            return "mirror, EON and metallic-roughness are mutually exclusive";
        if (eon_roughness && !(*eon_roughness >= 0.0f && *eon_roughness <= 1.0f))
            return "EON roughness must be in [0, 1]";
        if (metallic_roughness && !metallic_roughness->valid())
            return "metallic, roughness and roughness_y must be in [0, 1]";
        return nullptr;
    }

    // 定数材質の JSON では扱わないマップ強度と透過の設定を検出する．
    [[nodiscard]] bool has_non_constant_parameters() const noexcept
    {
        return normal_scale != 1.0f
            || alpha != 1.0f || alpha_cutoff != 0.5f || alpha_mode != AlphaMode::opaque;
    }
};

} // namespace renderer::scene
