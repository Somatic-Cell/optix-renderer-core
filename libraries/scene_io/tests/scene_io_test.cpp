#include <renderer/scene_io/build_scene.hpp>
#include <renderer/scene_io/scene_settings.hpp>
#include <renderer/mesh_io/load_scene.hpp>
#include <renderer/config_io/json_document.hpp>
#include <renderer/config_io/json_path.hpp>

#include <nlohmann/json.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{
namespace scene_io = renderer::scene_io;
using Json = nlohmann::json;
const std::filesystem::path data_directory(u8"" RENDERER_SCENE_IO_TEST_DATA);
const std::filesystem::path mesh_data_directory(u8"" RENDERER_SCENE_IO_MESH_TEST_DATA);

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template<class Function>
void reject(Function&& function, std::string_view fragment)
{
    try { function(); }
    catch (const std::exception& error)
    {
        if (std::string_view(error.what()).find(fragment) == std::string_view::npos)
            throw std::runtime_error("診断に期待した語句がありません '" + std::string(fragment)
                + "' in '" + error.what() + "'");
        return;
    }
    throw std::runtime_error("不正なシーンを受け入れました");
}

Json lamp_settings()
{
    return Json::parse(R"({
        "models": [{"id": "lamp", "path": "lamp.obj"}],
        "instances": [
            {"id": "left", "model": "lamp", "translation": [-2, 0, 0]},
            {"id": "right", "model": "lamp", "translation": [2, 0, 0],
             "material_overrides": {"panel": "off"}}
        ],
        "materials": [
            {"id": "off", "type": "lambert", "reflectance": [0.3, 0.3, 0.3]}
        ]
    })");
}

void check_geometry_sharing_and_materials()
{
    auto settings = lamp_settings().get<scene_io::SceneSettings>();
    scene_io::resolve_model_paths(settings, data_directory);
    const auto scene = scene_io::build_scene(settings);
    require(scene.geometry.meshes.size() == 2, "二台の照明器具がメッシュを共有していません");
    require(scene.geometry.instances.size() == 4, "モデル内の二部品が各配置に展開されていません");
    std::size_t emitting = 0;
    for (const auto& instance : scene.geometry.instances)
    {
        const auto& material = scene.materials.at(instance.material_index);
        if (material.emission.x > 0 || material.emission.y > 0 || material.emission.z > 0)
        {
            ++emitting;
            require(instance.name.starts_with("left/"), "消灯した配置に発光材質が残っています");
            require(scene.geometry.meshes.at(instance.mesh_index).triangles.size() == 2,
                "発光パネルの三角形数が違います");
        }
        if (instance.name.starts_with("right/"))
            require(instance.object_to_world.translation.x == 2, "配置変換が反映されていません");
    }
    require(emitting == 1, "片側の発光パネルだけが点灯していません");

    // 同じファイルを二つのモデル ID で参照した場合も形状を一度だけ読む．
    settings.models.push_back({"lamp_alias", data_directory / "." / "lamp.obj"});
    settings.instances[1].model = "lamp_alias";
    require(scene_io::build_scene(settings).geometry.meshes.size() == 2,
        "正規化した同一モデルパスを共有していません");
}

void check_independent_files()
{
    auto document = lamp_settings();
    document["models"].push_back({{"id", "floor"}, {"path", "floor.obj"}});
    document["instances"].push_back({{"id", "floor_placement"}, {"model", "floor"}});
    auto settings = document.get<scene_io::SceneSettings>();
    scene_io::resolve_model_paths(settings, data_directory);
    const auto scene = scene_io::build_scene(settings);
    require(scene.geometry.meshes.size() == 3 && scene.geometry.instances.size() == 5,
        "異なるモデルのメッシュまたは配置が欠落しています");
    const auto& floor = scene.geometry.instances.back();
    const auto& material = scene.materials.at(floor.material_index);
    require(std::abs(material.reflectance.x - 0.9f) < 1e-6f,
        "別ファイルの同名材質またはローカル材質番号が衝突しています");
    require(scene.geometry.meshes.at(floor.mesh_index).positions.front().x == -2,
        "別ファイルのローカルメッシュ番号が衝突しています");
}

void check_transform_composition()
{
    scene_io::SceneSettings settings;
    settings.models.push_back({"nested", mesh_data_directory / "instances.gltf"});
    scene_io::ModelInstance placement;
    placement.id = "placement";
    placement.model = "nested";
    placement.object_to_world = {{0, -1, 0, 1, 0, 0, 0, 0, 2}, {4, 5, 6}};
    settings.instances.push_back(placement);
    const auto original = renderer::mesh_io::load_scene(settings.models[0].path);
    const auto result = scene_io::build_scene(settings);
    require(result.geometry.meshes.size() == 1 && result.geometry.instances.size() == 2,
        "モデル内のインスタンスが失われています");
    for (std::size_t i = 0; i < original.geometry.instances.size(); ++i)
    {
        const auto& before = original.geometry.instances[i];
        const auto& after = result.geometry.instances[i];
        const auto point = original.geometry.meshes[before.mesh_index].positions[0];
        const auto expected = cuda_render_math::transform_point(placement.object_to_world,
            cuda_render_math::transform_point(before.object_to_world, point));
        const auto actual = cuda_render_math::transform_point(after.object_to_world, point);
        require(actual.x == expected.x && actual.y == expected.y && actual.z == expected.z,
            "モデルの配置とファイル内の親子変換の合成順が違います");
    }
    const Json encoded(settings);
    const auto restored = encoded.get<scene_io::SceneSettings>();
    require(Json(restored) == encoded, "行優先の 3 x 4 変換を往復できません");
}

void check_validation()
{
    auto invalid = lamp_settings();
    invalid["models"].push_back(invalid["models"][0]);
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "duplicate model");
    invalid = lamp_settings();
    invalid["instances"][1]["id"] = "left";
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "duplicate instance");
    invalid = lamp_settings();
    invalid["instances"][0]["model"] = "missing";
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "unknown model");
    invalid = lamp_settings();
    invalid["instances"][1]["material_overrides"]["panel"] = "missing";
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "unknown material");
    invalid = lamp_settings();
    invalid["materials"][0]["reflectance"] = {1.1, 0.5, 0.5};
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "reflectance");
    invalid = lamp_settings();
    invalid["materials"][0]["type"] = "ggx";
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "type");
    invalid = lamp_settings();
    invalid["instances"][0]["scale"] = {1, 0, 1};
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "inverse");
    invalid = lamp_settings();
    invalid["instances"][0]["transform"] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "cannot be combined");
    invalid = lamp_settings();
    invalid["models"][0]["typo"] = 1;
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "typo");
    invalid = lamp_settings();
    invalid["model_path"] = "lamp.obj";
    reject([&] { static_cast<void>(invalid.get<scene_io::SceneSettings>()); }, "model_path");

    auto unchanged = lamp_settings().get<scene_io::SceneSettings>();
    const Json before(unchanged);
    reject([&] { from_json(invalid, unchanged); }, "model_path");
    require(Json(unchanged) == before, "JSON 読み込み失敗で元の設定が変更されました");
    auto settings = lamp_settings().get<scene_io::SceneSettings>();
    settings.instances[0].material_overrides["unknown_model_material"] = "off";
    scene_io::resolve_model_paths(settings, data_directory);
    reject([&] { static_cast<void>(scene_io::build_scene(settings)); }, "unknown model material");

    settings = {};
    reject([&] { static_cast<void>(scene_io::build_scene(settings)); }, "at least one");
    settings = lamp_settings().get<scene_io::SceneSettings>();
    auto& material = settings.materials[0].material;
    material.metallic_roughness.emplace().roughness_y = 1.1f;
    reject([&] { static_cast<void>(Json(settings)); }, "roughness_y");
    material.metallic_roughness.reset();
    material.textures.push_back({renderer::scene::TextureSemantic::base_color, "ignored.png"});
    reject([&] { static_cast<void>(Json(settings)); }, "constant Lambert");

    settings = lamp_settings().get<scene_io::SceneSettings>();
    settings.models[0].path = data_directory / "ambiguous.gltf";
    settings.instances.resize(1);
    settings.instances[0].material_overrides["duplicate"] = "off";
    reject([&] { static_cast<void>(scene_io::build_scene(settings)); }, "ambiguous");
}

void check_legacy_and_paths()
{
    const Json legacy{{"model_path", "lamp.obj"}};
    auto settings = legacy.get<scene_io::SceneSettings>();
    require(settings.models.size() == 1 && settings.instances.size() == 1,
        "旧 model_path を一つのモデルと配置に正規化していません");
    require(settings.instances[0].model == settings.models[0].id,
        "旧 model_path の配置がモデルを参照していません");
    const auto normalized = Json(settings);
    require(!normalized.contains("model_path") && normalized["models"][0]["path"] == "lamp.obj",
        "保存時に旧 model_path の内部経路を残しています");
    require(Json(normalized.get<scene_io::SceneSettings>()) == normalized,
        "正規化した旧設定が往復できません");
    scene_io::resolve_model_paths(settings, data_directory);
    require(scene_io::build_scene(settings).geometry.instances.size() == 2,
        "旧設定のモデルを読み込めません");
    require(Json(scene_io::relative_model_paths(settings, data_directory)) == normalized,
        "旧設定のモデルパスを相対化できません");

    settings = lamp_settings().get<scene_io::SceneSettings>();
    const auto relative = settings.models[0].path;
    scene_io::resolve_model_paths(settings, data_directory);
    require(settings.models[0].path == (data_directory / relative).lexically_normal(),
        "設定ファイルの場所からモデルを解決していません");
    const auto encoded = Json(scene_io::relative_model_paths(settings, data_directory));
    require(encoded["models"][0]["path"] == "lamp.obj", "モデルパスを相対化できません");
    require(Json(scene_io::SceneSettings{}) == Json::object(), "空の旧シーン設定が変わっています");
}

void check_override_before_shading_validation()
{
    scene_io::SceneSettings settings;
    settings.models.push_back({"source", data_directory / "override_source.obj"});
    settings.instances.push_back({.id = "placement", .model = "source",
        .object_to_world = {}, .material_overrides = {}});
    scene_io::NamedMaterial fixed;
    fixed.id = "fixed";
    fixed.material.reflectance = {0.5f, 0.5f, 0.5f};
    settings.materials.push_back(fixed);

    const auto original = scene_io::build_scene(settings);
    const auto original_material = original.geometry.instances[0].material_index;
    require(original.materials[original_material].reflectance.x == 2.0f,
        "未対応の元反射率を clamp または拒否しています");

    settings.instances[0].material_overrides["surface"] = "fixed";
    const auto replaced = scene_io::build_scene(settings);
    renderer::scene::validate_scene(replaced);
    const auto& material = replaced.materials[replaced.geometry.instances[0].material_index];
    require(material.name == "fixed" && material.reflectance.x == 0.5f && !material.requires_override,
        "上書き前の元材質の制約が明示的な置換を妨げています");
}

void check_vertex_color_override()
{
    scene_io::SceneSettings settings;
    settings.models.push_back({"source", mesh_data_directory / "vertex_colors.gltf"});
    settings.instances.push_back({.id = "placement", .model = "source",
        .object_to_world = {}, .material_overrides = {}});
    scene_io::NamedMaterial fixed;
    fixed.id = "fixed";
    settings.materials.push_back(fixed);

    const auto original = scene_io::build_scene(settings);
    require(original.geometry.instances.size() == 2
        && original.geometry.instances[0].uses_vertex_colors != original.geometry.instances[1].uses_vertex_colors,
        "頂点色の使用状態が配置の組み立てで失われています");
    settings.instances[0].material_overrides["shared"] = "fixed";
    const auto replaced = scene_io::build_scene(settings);
    for (const auto& instance : replaced.geometry.instances)
    {
        require(!instance.uses_vertex_colors, "明示的な定数材質の置換後も元の頂点色を要求しています");
        require(replaced.materials[instance.material_index].name == "fixed",
            "共有材質の置換が全ての対象 mesh に適用されていません");
    }
}

void check_base_color_preview()
{
    auto settings = Json::parse(R"({
        "models": [{"id": "m", "path": "materials.obj"}],
        "materials": [{"id": "fixed"}],
        "instances": [
            {"id": "original", "model": "m"},
            {"id": "preview", "model": "m", "material_mode": "opaque_base_color_lambert",
             "material_overrides": {"matte": "fixed"}}
        ]
    })").get<scene_io::SceneSettings>();
    require(Json(settings)["instances"][1]["material_mode"] == "opaque_base_color_lambert",
        "プレビュー指定が保存されません");
    scene_io::resolve_model_paths(settings, mesh_data_directory);
    const auto scene = scene_io::build_scene(settings);
    bool textured = false, replaced = false, original = false;
    for (const auto& instance : scene.geometry.instances)
    {
        const auto& m = scene.materials.at(instance.material_index);
        if (instance.name.starts_with("original/"))
        {
            if (m.name == "textured") original = m.requires_override && !m.textures.empty();
            continue;
        }
        if (m.name == "fixed") replaced = true;
        if (m.name == "textured")
            textured = m.base_color_texture == (mesh_data_directory / "checker.png").lexically_normal()
                && !m.requires_override && m.textures.empty() && std::abs(m.reflectance.x - 0.7f) < 1e-6f;
    }
    require(textured && replaced && original, "基底色の変換，個別の上書き，元材質の保持を確認できません");
}

void check_masked_base_color_preview()
{
    auto settings = Json::parse(R"({
        "models": [{"id": "m", "path": "material_instances.gltf"}],
        "materials": [{"id": "fixed"}],
        "instances": [
            {"id": "masked", "model": "m", "material_mode": "base_color_lambert"},
            {"id": "opaque", "model": "m", "material_mode": "opaque_base_color_lambert"},
            {"id": "replaced", "model": "m", "material_mode": "base_color_lambert",
             "material_overrides": {"pbr_panel": "fixed"}},
            {"id": "mapped", "model": "m", "material_mode": "normal_mapped_lambert"},
            {"id": "flipped", "model": "m", "material_mode": "normal_mapped_lambert", "flip_normal_y": true},
            {"id": "mr", "model": "m", "material_mode": "metallic_roughness"}
        ]
    })").get<scene_io::SceneSettings>();
    const auto saved = Json(settings);
    require(saved["instances"][0]["material_mode"] == "base_color_lambert"
        && saved["instances"][3]["material_mode"] == "normal_mapped_lambert"
        && saved["instances"][4]["flip_normal_y"] == true,
        "マスクと法線マップを保持するプレビュー指定が保存されません");
    scene_io::resolve_model_paths(settings, mesh_data_directory);
    const auto scene = scene_io::build_scene(settings);
    const auto& instances = scene.geometry.instances;
    require(instances.size() == 12 && instances[0].material_index == instances[1].material_index
        && instances[6].material_index == instances[7].material_index
        && instances[6].material_index == instances[8].material_index,
        "同じ変換モードの材質が共有されていません");
    require(!instances[6].flip_normal_y && instances[8].flip_normal_y,
        "法線マップの Y 規約を配置ごとに指定できません");
    const auto& masked = scene.materials.at(instances[0].material_index);
    const auto& opaque = scene.materials.at(instances[2].material_index);
    require(masked.alpha_mode == renderer::scene::AlphaMode::mask && masked.double_sided
        && std::abs(masked.alpha - 0.8f) < 1e-6f && std::abs(masked.alpha_cutoff - 0.35f) < 1e-6f
        && masked.base_color_texture == (mesh_data_directory / "albedo.png").lexically_normal()
        && !masked.metallic_roughness && !masked.requires_override && masked.textures.empty(),
        "基底色とアルファマスクを保持した Lambert 材質に変換できません");
    require(opaque.alpha_mode == renderer::scene::AlphaMode::opaque && opaque.alpha == 1.0f
        && !opaque.double_sided && opaque.base_color_texture == masked.base_color_texture,
        "不透明プレビューとマスク付きプレビューが混同されています");
    require(scene.materials.at(instances[4].material_index).name == "fixed",
        "マスク付きプレビューよりも個別の材質指定が優先されていません");
    const auto& mapped = scene.materials.at(instances[6].material_index);
    require(mapped.alpha_mode == masked.alpha_mode && mapped.alpha == masked.alpha
        && mapped.alpha_cutoff == masked.alpha_cutoff && mapped.double_sided
        && mapped.base_color_texture == masked.base_color_texture && !mapped.metallic_roughness
        && !mapped.requires_override && mapped.textures.size() == 1
        && mapped.source_file == (mesh_data_directory / "material_instances.gltf").lexically_normal()
        && mapped.textures[0].semantic == renderer::scene::TextureSemantic::normal
        && mapped.textures[0].source == "normal.png" && std::abs(mapped.normal_scale - 0.6f) < 1e-6f,
        "接空間法線マップと強度を保持した Lambert 材質に変換できません");
    const auto& mr = scene.materials.at(instances[10].material_index);
    require(saved["instances"][5]["material_mode"] == "metallic_roughness"
        && mr.metallic_roughness && mr.metallic_roughness->metallic == 0.25f
        && std::abs(mr.metallic_roughness->roughness - 0.7f) < 1e-6f && !mr.metallic_roughness->roughness_y
        && mr.textures.size() == 3 && mr.base_color_texture == mapped.base_color_texture
        && mr.alpha_mode == mapped.alpha_mode && mr.normal_scale == mapped.normal_scale
        && mr.emission.x > 0 && mr.two_sided_emission && !mr.requires_override,
        "金属度と粗さの変換時に係数，マップ，マスクまたは発光が失われました");
}

void check_metallic_roughness_override()
{
    auto document = lamp_settings();
    document["materials"][0] = {{"id", "off"}, {"type", "metallic_roughness"},
        {"base_color", {0.5, 0.25, 1.0}}, {"metallic", 1.0}, {"roughness", 0.25}, {"roughness_y", 0.75}};
    const auto saved = Json(document.get<scene_io::SceneSettings>());
    auto settings = saved.get<scene_io::SceneSettings>();
    scene_io::resolve_model_paths(settings, data_directory);
    const auto scene = scene_io::build_scene(settings);
    const auto& material = scene.materials.front();
    require(material.reflectance.x == 0.5f && material.metallic_roughness
        && material.metallic_roughness->metallic == 1.0f && material.metallic_roughness->roughness == 0.25f
        && material.metallic_roughness->roughness_y == 0.75f, "異方性材質の読み書きに失敗しました");
}

void check_material_adjustments()
{
    auto document = Json::parse(R"({
        "models": [{"id": "m", "path": "material_instances.gltf"}],
        "materials": [{"id": "fixed"}],
        "instances": [
            {"id": "original", "model": "m", "material_mode": "metallic_roughness"},
            {"id": "scaled", "model": "m", "material_mode": "metallic_roughness",
             "material_adjustments": [{"material_index": 0, "roughness_scale": 0.5, "metallic": 0}]},
            {"id": "constant", "model": "m", "material_mode": "metallic_roughness",
             "material_adjustments": [{"material_name": "pbr_panel", "roughness": 0.25, "normal_scale": 0}]},
            {"id": "all", "model": "m", "material_override": "fixed"}
        ]
    })");
    auto settings = Json(document.get<scene_io::SceneSettings>()).get<scene_io::SceneSettings>();
    scene_io::resolve_model_paths(settings, mesh_data_directory);
    const auto scene = scene_io::build_scene(settings);
    const auto& nodes = scene.geometry.instances;
    using renderer::scene::TextureSemantic;
    const auto& original = scene.materials.at(nodes.at(0).material_index);
    const auto& scaled = scene.materials.at(nodes.at(2).material_index);
    const auto& fixed = scene.materials.at(nodes.at(4).material_index);
    require(nodes.at(2).material_index == nodes.at(3).material_index && original.textures.size() == 3
        && scaled.textures.size() == 2 && scaled.metallic_roughness->metallic == 0
        && scaled.metallic_roughness->roughness == original.metallic_roughness->roughness * 0.5f
        && scaled.normal_scale == original.normal_scale && scaled.base_color_texture == original.base_color_texture,
        "配置ごとの粗さ倍率，定数の金属度または共有範囲が不正です");
    require(fixed.metallic_roughness->roughness == 0.25f && fixed.textures.size() == 1
        && fixed.textures.front().semantic == TextureSemantic::metallic && fixed.alpha_mode == original.alpha_mode,
        "定数に変更したチャネル以外の情報が失われました");
    require(nodes.at(6).material_index == 0 && nodes.at(7).material_index == 0,
        "配置全体に対する上書きが反映されません");

    auto& scaled_instance = settings.instances[1];
    scaled_instance.material_adjustments[0].roughness = 0.2f;
    reject([&] { static_cast<void>(Json(settings)); }, "roughness_scale");
    scaled_instance.material_adjustments[0].roughness.reset();
    scaled_instance.material_overrides["pbr_panel"] = "fixed";
    reject([&] { static_cast<void>(scene_io::build_scene(settings)); }, "conflicting");
    scaled_instance.material_overrides.clear();
    scaled_instance.material_adjustments[0].material_index = 999;
    reject([&] { static_cast<void>(scene_io::build_scene(settings)); }, "unused");
}

void check_eon_override()
{
    auto document = lamp_settings();
    auto& entry = document["materials"][0];
    entry["type"] = "eon";
    reject([&] { static_cast<void>(document.get<scene_io::SceneSettings>()); }, "roughness");
    entry["roughness"] = 1.1f;
    reject([&] { static_cast<void>(document.get<scene_io::SceneSettings>()); }, "roughness");
    entry["roughness"] = 0.0f;
    auto settings = document.get<scene_io::SceneSettings>();
    const auto saved = Json(settings)["materials"][0];
    require(saved["type"] == "eon" && saved["roughness"] == 0.0f, "粗さ 0 の EON を保存できません");
    settings.materials[0].material.mirror = true;
    reject([&] { static_cast<void>(Json(settings)); }, "EON");
}

void check_mirror_override()
{
    auto document = lamp_settings();
    document["materials"][0]["type"] = "mirror";
    auto settings = document.get<scene_io::SceneSettings>();
    require(Json(settings)["materials"][0]["type"] == "mirror", "鏡面材質の種別が保存されません");
    scene_io::resolve_model_paths(settings, data_directory);
    const auto scene = scene_io::build_scene(settings);
    require(scene.materials.front().mirror && scene.materials.front().reflectance.x == 0.3f,
        "鏡面の反射率が読み込まれません");
    settings.materials[0].material.metallic_roughness.emplace();
    reject([&] { static_cast<void>(Json(settings)); }, "mirror");
}

void check_external_scene()
{
    const auto path = data_directory / "scene.json";
    const auto settings = scene_io::load_scene_settings(path);
    require(settings.models[0].path == (data_directory / "lamp.obj").lexically_normal(),
        "外部シーン内のモデルを外部シーンの場所から解決していません");
    require(scene_io::build_scene(settings).geometry.instances.size() == 2,
        "外部シーンを構築できません");
}
} // namespace

int main()
{
    try
    {
        check_geometry_sharing_and_materials();
        check_independent_files();
        check_transform_composition();
        check_validation();
        check_legacy_and_paths();
        check_external_scene();
        check_override_before_shading_validation();
        check_vertex_color_override();
        check_base_color_preview();
        check_masked_base_color_preview();
        check_metallic_roughness_override();
        check_material_adjustments();
        check_eon_override();
        check_mirror_override();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}