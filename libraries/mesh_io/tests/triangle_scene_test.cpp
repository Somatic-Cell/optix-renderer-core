#include <renderer/mesh_io/load_scene.hpp>
#include <renderer/mesh_io/load_triangle_scene.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{
const std::filesystem::path data_directory(u8"" RENDERER_MESH_TEST_DATA);

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

bool near(float a, float b) { return std::abs(a - b) < 1e-6f; }

const renderer::scene::Material& material(const renderer::scene::Scene& scene, std::string_view name)
{
    for (const auto& value : scene.materials)
        if (value.name == name) return value;
    throw std::runtime_error("入力の材質名が保持されていません");
}

void check_obj()
{
    const auto scene = renderer::mesh_io::load_scene(data_directory / "materials.obj");
    require(scene.geometry.instances.size() == 3, "材質ごとの三つの配置が必要です");
    bool saw_matte = false;
    bool saw_panel = false;
    bool saw_textured = false;
    for (const auto& instance : scene.geometry.instances)
    {
        const auto& m = scene.materials.at(instance.material_index);
        const auto& mesh = scene.geometry.meshes.at(instance.mesh_index);
        saw_matte |= m.name == "matte";
        saw_panel |= m.name == "panel";
        saw_textured |= m.name == "textured";
        require(mesh.positions.size() == 3 && mesh.triangles.size() == 1, "三角形の形状が違います");
        require(mesh.normals.size() == 3 && mesh.texcoords.size() == 3, "頂点属性が失われています");
        for (const auto& normal : mesh.normals)
            require(normal.x == 0 && normal.y == 0 && normal.z == 1, "法線が違います");
        const auto uv_sum = mesh.texcoords[0] + mesh.texcoords[1] + mesh.texcoords[2];
        require(uv_sum.x == 1 && uv_sum.y == 1, "UV が変更されています");
    }
    require(saw_matte && saw_panel && saw_textured, "配置が別の材質を参照しています");
    const auto& matte = material(scene, "matte");
    require(near(matte.reflectance.x, 0.2f) && near(matte.reflectance.y, 0.4f)
        && near(matte.reflectance.z, 0.6f), "拡散反射率が違います");
    require(!matte.requires_override, "定数 Lambert 材質を未対応と判定しています");
    require(matte.emission.x == 0 && matte.emission.y == 0 && matte.emission.z == 0,
        "非発光材質に発光を追加しています");
    const auto& panel = material(scene, "panel");
    require(panel.emission.x == 4 && panel.emission.y == 2 && panel.emission.z == 1,
        "発光色が失われています");
    require(!panel.requires_override, "定数発光材質を未対応と判定しています");
    const auto& textured = material(scene, "textured");
    require(textured.requires_override && !textured.textures.empty(),
        "テクスチャを黙って定数に置き換えています");
    require(textured.textures[0].source == "checker.png" && textured.textures[0].uv_set == 0,
        "入力のテクスチャ参照を保持できていません");
    require(textured.source_file.is_absolute() && textured.source_file.filename() == "materials.obj",
        "相対テクスチャの参照元ファイルを保持できていません");
}

void check_gltf()
{
    const auto scene = renderer::mesh_io::load_scene(data_directory / "material_instances.gltf");
    require(scene.geometry.meshes.size() == 1 && scene.geometry.instances.size() == 2,
        "材質の読み込みで共有メッシュが複製されています");
    const auto& a = scene.geometry.instances[0];
    const auto& b = scene.geometry.instances[1];
    require(a.material_index == b.material_index, "同一モデルの材質を共有していません");
    const auto& m = scene.materials.at(a.material_index);
    require(m.name == "pbr_panel" && m.two_sided_emission, "材質の名前または両面指定が違います");
    require(near(m.emission.x, 4) && near(m.emission.y, 2) && near(m.emission.z, 1),
        "KHR_materials_emissive_strength が反映されていません");
    require(m.requires_override && m.import_diagnostic.find("metallic-roughness") != std::string::npos,
        "PBR 材質を黙って Lambert に置き換えています");
    const auto& mesh = scene.geometry.meshes[0];
    require(mesh.normals.size() == 3 && mesh.texcoords.size() == 3 && mesh.tangents.size() == 3,
        "glTF の頂点属性が失われています");
    // glTF の接線空間は Assimp が読み込み時に従法線へ展開する．その向きを符号へ戻す．
    for (const auto& tangent : mesh.tangents)
        require(tangent.x == 1 && tangent.y == 0 && tangent.z == 0
            && tangent.w == 1, "接線空間が不正です");
    const auto legacy = renderer::mesh_io::load_triangle_scene(data_directory / "material_instances.gltf");
    require(legacy.meshes.size() == 1 && legacy.instances.size() == 2,
        "未対応 BSDF が形状の読み込みを妨げています");
}

void check_analytic_light()
{
    const auto scene = renderer::mesh_io::load_scene(data_directory / "analytic_light.gltf");
    require(scene.unimported_light_count == 1,
        "未対応の明示光源を黙って省略しています");
    require(scene.geometry.instances.size() == 2, "光源が形状の読み込みを妨げています");
}

void check_unsupported_materials()
{
    const auto scene = renderer::mesh_io::load_scene(data_directory / "unsupported.obj");
    require(material(scene, "mirror").import_diagnostic.find("OBJ illumination") != std::string::npos,
        "Assimp が変換した鏡面モデルを Lambert と誤認しています");
    require(material(scene, "transparent").import_diagnostic.find("opacity") != std::string::npos,
        "半透明の材質を不透明と誤認しています");
    require(material(scene, "specular").import_diagnostic.find("specular") != std::string::npos,
        "鏡面反射項を無視しています");
    require(!material(scene, "diffuse").requires_override,
        "illum 1 では利用されない Ks によって拡散材質を拒否しています");
}
void check_vertex_color_scope()
{
    const auto scene = renderer::mesh_io::load_scene(data_directory / "vertex_colors.gltf");
    require(scene.geometry.instances.size() == 2, "頂点色テストの二つの配置がありません");
    const auto& a = scene.geometry.instances[0];
    const auto& b = scene.geometry.instances[1];
    require(a.material_index == b.material_index, "共有する元材質が複製されています");
    require(a.uses_vertex_colors != b.uses_vertex_colors,
        "一方だけにある頂点色の使用状態が別の mesh へ波及しています");
    require(scene.materials[a.material_index].import_diagnostic.find("vertex colors") == std::string::npos,
        "mesh ごとの頂点色を共有材質の制約に格納しています");
}

} // namespace

int main()
{
    try
    {
        check_obj();
        check_gltf();
        check_analytic_light();
        check_unsupported_materials();
        check_vertex_color_scope();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
