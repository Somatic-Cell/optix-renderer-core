#include "../src/scene_preparation.hpp"

#include <renderer/config_io/json_document.hpp>
#include <renderer/scene_io/build_scene.hpp>

#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace
{
namespace rt = renderer::simple_raytracer;
namespace scene = renderer::scene;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template<class F>
void rejects(F operation)
{
    try { operation(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("無効な直接照明または Scene が受理されました");
}

scene::Scene triangle()
{
    scene::Scene result;
    result.geometry.meshes.push_back({
        .positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, .triangles = {{0, 1, 2}}});
    result.geometry.instances.push_back({.mesh_index = 0});
    result.materials[0].name = "used";
    return result;
}

void check_materials()
{
    auto source = triangle();
    scene::Material unused;
    unused.name = "unused";
    unused.reflectance.x = (std::numeric_limits<float>::quiet_NaN)();
    unused.requires_override = true;
    source.materials.push_back(unused);
    auto prepared = rt::detail::prepare_scene(source, rt::Visualization::direct_lighting);
    require(!prepared.direct_lighting_unavailable_reason && prepared.lights.empty(),
        "未使用材質の条件が，使用材質に波及しています");

    // 説明文だけを編集しても，使用可否は変わらない．
    source.materials[0].import_diagnostic = "元ファイルについての説明";
    require(!rt::detail::prepare_scene(source, rt::Visualization::direct_lighting)
        .direct_lighting_unavailable_reason, "診断文を判定状態として使っています");
    source.materials[0].requires_override = true;
    source.materials[0].import_diagnostic.clear();
    prepared = rt::detail::prepare_scene(source, rt::Visualization::geometric_normal);
    require(prepared.direct_lighting_unavailable_reason.has_value(),
        "診断文が空でも，未対応材質の状態を保持する必要があります");
    rejects([&] { static_cast<void>(rt::detail::prepare_scene(source, rt::Visualization::direct_lighting)); });

    source = triangle();
    source.materials[0].reflectance.x = 2;
    prepared = rt::detail::prepare_scene(source, rt::Visualization::mesh_id);
    require(prepared.direct_lighting_unavailable_reason.has_value(), "使用材質の反射率を検証していません");
    rejects([&] { static_cast<void>(rt::detail::prepare_scene(source, rt::Visualization::direct_lighting)); });

    source = triangle();
    source.materials[0].emission.z = -1;
    require(rt::detail::prepare_scene(source, rt::Visualization::mesh_id)
        .direct_lighting_unavailable_reason.has_value(), "負の放射輝度を受理しています");
    source = triangle();
    source.geometry.instances[0].uses_vertex_colors = true;
    require(rt::detail::prepare_scene(source, rt::Visualization::shading_normal)
        .direct_lighting_unavailable_reason.has_value(), "未対応の頂点色を無視しています");
    source = triangle();
    source.materials[0].textures.push_back({scene::TextureSemantic::base_color, "albedo.png"});
    require(rt::detail::prepare_scene(source, rt::Visualization::mesh_id)
        .direct_lighting_unavailable_reason.has_value(), "未対応のテクスチャを無視しています");
    source = triangle();
    source.unimported_light_count = 1;
    require(rt::detail::prepare_scene(source, rt::Visualization::mesh_id)
        .direct_lighting_unavailable_reason.has_value(), "未取り込みの光源を無視しています");
}

void check_normal_map()
{
    auto source = triangle();
    auto& m = source.materials[0];
    m.textures.push_back({scene::TextureSemantic::normal, "normal.png"});
    const auto prepare = [&] { return rt::detail::prepare_scene(source, rt::Visualization::direct_lighting); };
    m.normal_scale = 0;
    require(!prepare().direct_lighting_unavailable_reason && source.geometry.meshes[0].tangents.empty(),
        "強度 0 の法線マップに接線を要求しています");
    m.normal_scale = 0.6f;
    rejects(prepare); // UV0 がない
    auto& mesh = source.geometry.meshes[0];
    mesh.texcoords = {{0, 0}, {1, 0}, {0, 1}};
    require(!prepare().direct_lighting_unavailable_reason && mesh.tangents.size() == 3,
        "法線マップ付き Lambert の接線が準備されません");
    m.normal_scale = (std::numeric_limits<float>::quiet_NaN)();
    rejects(prepare);
    m.normal_scale = 1;
    m.textures.front().semantic = scene::TextureSemantic::height;
    rejects(prepare);
}

void check_metallic_roughness()
{
    auto source = triangle();
    auto& mesh = source.geometry.meshes[0];
    auto& mr = source.materials[0].metallic_roughness.emplace();
    const auto preview = [&] { return rt::detail::prepare_scene(source, rt::Visualization::metallic_roughness); };
    const auto direct = [&] { return rt::detail::prepare_scene(source, rt::Visualization::direct_lighting); };
    const auto prepared = preview();
    require(prepared.materials_available && !prepared.direct_lighting_unavailable_reason
        && direct().materials_available && mesh.tangents.empty(),
        "等方性の定数材質で接線や UV なしに直接照明を利用できません");
    mr.roughness_y = 0.25f;
    rejects(preview); // 接線も UV0 もない
    rejects(direct);
    mesh.texcoords = {{0, 0}, {1, 0}, {0, 1}};
    require(direct().materials_available && mesh.tangents.size() == 3,
        "法線マップなしの異方性材質に接線が生成されません");
    mesh.texcoords.clear();
    require(direct().materials_available, "既存の接線のある定数材質に UV を要求しています");
    mr.metallic = (std::numeric_limits<float>::quiet_NaN)();
    rejects(preview);
    rejects(direct);
}

void check_alpha_mask()
{
    auto source = triangle();
    auto& material = source.materials[0];
    material.alpha_mode = scene::AlphaMode::mask;
    material.alpha = 0.5f;
    const auto prepare = [&] { return rt::detail::prepare_scene(source, rt::Visualization::direct_lighting); };
    require(!prepare().direct_lighting_unavailable_reason, "定数マスクに UV を要求しています");
    material.alpha_cutoff = (std::numeric_limits<float>::quiet_NaN)();
    rejects(prepare);
    material.alpha_cutoff = 0.5f;
    material.alpha = -1;
    rejects(prepare);
    material.alpha = 1;
    material.emission.x = 1;
    rejects(prepare);
    material.emission.x = 0;
    material.alpha_mode = scene::AlphaMode::blend;
    rejects(prepare);
}

void check_geometry_and_distribution()
{
    auto source = triangle();
    source.geometry.meshes[0].triangles[0][2] = 3;
    rejects([&] { static_cast<void>(rt::detail::prepare_scene(source, rt::Visualization::mesh_id)); });

    source = triangle();
    source.materials[0].emission = {1, 1, 1};
    source.geometry.meshes[0].positions[2] = {0, 0, 0};
    auto prepared = rt::detail::prepare_scene(source, rt::Visualization::mesh_id);
    require(prepared.direct_lighting_unavailable_reason.has_value() && prepared.lights.empty(),
        "退化光源の拒否を，形状表示でも fatal error にしています");
    rejects([&] { static_cast<void>(rt::detail::prepare_scene(source, rt::Visualization::direct_lighting)); });

    source = triangle();
    source.materials[0].emission = {1, 1, 1};
    source.geometry.instances[0].object_to_world.linear = cuda_render_math::mat3f{1e20f};
    prepared = rt::detail::prepare_scene(source, rt::Visualization::mesh_id);
    require(prepared.direct_lighting_unavailable_reason.has_value(),
        "GPU の面積 PDF 範囲外の光源を使用可能として公開しています");
    rejects([&] { static_cast<void>(rt::detail::prepare_scene(source, rt::Visualization::direct_lighting)); });
}

void check_shipped_scene(const std::filesystem::path& path)
{
    auto document = renderer::config_io::load_json_document(path);
    auto settings = document.at("scene").get<renderer::scene_io::SceneSettings>();
    renderer::scene_io::resolve_model_paths(settings, path.parent_path());
    auto source = renderer::scene_io::build_scene(settings);
    auto prepared = rt::detail::prepare_scene(source, rt::Visualization::direct_lighting);
    require(source.geometry.meshes.size() == 3 && source.geometry.instances.size() == 5
        && prepared.lights.size() == 2, "配布シーンの共有形状・配置・二つの光源が構築されません");

    // 二つの配置は同じ mesh を使うが，一方だけ発光を無効にできる．
    const auto first = prepared.lights[0].instance_index;
    const auto second = prepared.lights[1].instance_index;
    require(source.geometry.instances[first].mesh_index == source.geometry.instances[second].mesh_index,
        "光源の配置間で geometry が共有されていません");
    scene::Material dark;
    dark.name = "explicit_off";
    source.geometry.instances[second].material_index = static_cast<std::uint32_t>(source.materials.size());
    source.materials.push_back(dark);
    prepared = rt::detail::prepare_scene(source, rt::Visualization::direct_lighting);
    require(prepared.lights.size() == 1 && source.geometry.meshes.size() == 3,
        "配置ごとの材質変更が，他の配置または共有 geometry に波及しています");
}
} // namespace

int main(int argc, char** argv)
{
    try
    {
        require(argc == 2, "配布シーンのパスを指定してください");
        check_materials();
        check_normal_map();
        check_metallic_roughness();
        check_alpha_mask();
        check_geometry_and_distribution();
        check_shipped_scene(std::filesystem::absolute(argv[1]).lexically_normal());
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
