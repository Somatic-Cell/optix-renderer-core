#pragma once

#include <renderer/scene/material.hpp>
#include <cuda_render_math/affine_transform.hpp>
#include <nlohmann/json_fwd.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace renderer::scene_io
{

struct ModelSource
{
    std::string id;
    std::filesystem::path path;
};

enum class MaterialMode
{
    imported,
    opaque_base_color_lambert, // 基底色のみを使い，常に不透明にする
    base_color_lambert,        // 基底色と MASK を使う．BLEND は未対応
    normal_mapped_lambert,     // 基底色と MASK に加えて接空間法線マップを使う
    metallic_roughness         // 上記に加え金属度，粗さ，定数発光を使う．その他のローブは除く
};

// モデル内の材質を名前または読み込み後の 0 始まりの番号で指定する．
// Assimp の材質番号は元ファイルの配列順と異なる場合がある．
struct MaterialAdjustment
{
    std::optional<std::string> material_name;
    std::optional<std::uint32_t> material_index;
    std::optional<float> metallic;  // 定数に置き換え，対応マップを除く
    std::optional<float> roughness; // 同様に両軸を同じ値にする
    std::optional<float> roughness_scale; // マップを保ち，両軸の係数に掛ける
    std::optional<float> normal_scale;    // 法線マップの強度
};

// 一つのファイル内のノードをまとめて配置する
struct ModelInstance
{
    std::string id;
    std::string model;
    cuda_render_math::affine_transform3f object_to_world{};
    
    // ファイル内の材質名と，このシーンで宣言した材質 ID との対応関係
    std::map<std::string, std::string, std::less<>> material_overrides;
    // 名前で上書きしなかった材質にだけ適用する
    MaterialMode material_mode = MaterialMode::imported;
    bool flip_normal_y = false; // 接空間法線マップが -Y 規約のモデルで指定
    std::optional<std::string> material_override{}; // この配置全体に一つの材質 ID を指定する
    std::vector<MaterialAdjustment> material_adjustments{};
};

struct NamedMaterial
{
    std::string id;
    scene::Material material;
};

struct SceneSettings
{
    std::vector<ModelSource>    models;
    std::vector<ModelInstance>  instances;
    std::vector<NamedMaterial>  materials;
    bool allow_unimported_lights = false;
};

void from_json(
    const nlohmann::json& document, 
    SceneSettings& value
);

void to_json(
    nlohmann::json& document, 
    const SceneSettings& value
);

void validate_scene_settings(const SceneSettings& value);

// モデルが参照する画像等は，モデルのインポータがモデルの場所から解決する
void resolve_model_paths(
    SceneSettings& value, 
    const std::filesystem::path& directory
);

[[nodiscard]] SceneSettings relative_model_paths(
    const SceneSettings& value, 
    const std::filesystem::path& directory
);

[[nodiscard]] SceneSettings load_scene_settings(const std::filesystem::path& path);

} // namespace renderer::scene_io