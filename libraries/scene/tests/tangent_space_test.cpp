#include <renderer/scene/scene.hpp>
#include <renderer/scene/tangent_space.hpp>

#include <iostream>
#include <stdexcept>

namespace
{
using namespace renderer::scene;
using cuda_render_math::vec4f;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

Scene make_scene()
{
    Scene scene;
    scene.geometry.meshes.push_back({
        .positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {-1, 1, 0}},
        .triangles = {{0, 1, 2}, {0, 2, 3}},
        .normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1}},
        .texcoords = {{0, 0}, {1, 0}, {0, 1}, {-1, 1}}});
    scene.materials.emplace_back().textures.push_back({TextureSemantic::normal, "normal.png"});
    scene.geometry.instances.push_back({.mesh_index = 0});
    scene.geometry.instances.push_back({.mesh_index = 0, .material_index = 1});
    return scene;
}

void check_mirrored_uv()
{
    auto scene = make_scene();
    auto& mesh = scene.geometry.meshes[0];
    mesh.texcoords[3].x = 1; // 共有辺 (0, 2) の片側だけ U を反転する．
    const auto original = mesh;
    validate_scene(scene);
    prepare_tangents(scene);
    validate_scene(scene);
    require(mesh.tangents.size() == 6 && mesh.triangles.size() == 2, "鏡映境界の頂点分割が不正です");
    for (std::size_t face = 0; face < 2; ++face)
    {
        const float sign = face == 0 ? 1.0f : -1.0f;
        for (std::size_t corner = 0; corner < 3; ++corner)
        {
            const auto i = mesh.triangles[face][corner];
            const auto j = original.triangles[face][corner];
            require(length_squared(mesh.positions[i] - original.positions[j]) == 0
                && length_squared(mesh.normals[i] - original.normals[j]) == 0
                && length_squared(mesh.texcoords[i] - original.texcoords[j]) == 0,
                "頂点分割で面の順序または頂点属性が変化しました");
            require(length_squared(mesh.tangents[i] - vec4f{sign, 0, 0, sign}) < 1e-10f,
                "接線または従法線の向きが不正です");
        }
    }
    const auto indices = mesh.triangles;
    prepare_tangents(scene);
    require(mesh.triangles == indices && mesh.tangents.size() == 6, "再実行で頂点が再分割されました");
}

void check_selection()
{
    auto scene = make_scene();
    auto& mesh = scene.geometry.meshes[0];
    mesh.tangents.assign(4, vec4f{0, 1, 0, -1});
    validate_scene(scene);
    prepare_tangents(scene);
    require(mesh.tangents.size() == 4, "既存の接線が失われました");
    for (const auto t : mesh.tangents)
        require(t.y == 1 && t.w == -1, "既存の接線を上書きしています");

    mesh.tangents.clear();
    mesh.normals.clear();
    prepare_tangents(scene);
    require(mesh.tangents.size() == mesh.positions.size() && mesh.tangents.at(0).x > 0.9999f,
        "面法線からの接線生成が不正です");

    mesh.tangents.clear();
    mesh.texcoords.assign(mesh.positions.size(), {});
    scene.materials[1].textures[0].semantic = TextureSemantic::normal_camera;
    prepare_tangents(scene);
    require(mesh.tangents.empty(), "接空間法線マップのないメッシュに接線を生成しています");
    mesh.texcoords.clear();
    scene.materials[1].textures[0].semantic = TextureSemantic::normal;
    try { prepare_tangents(scene); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("UV0 のないメッシュに接空間法線マップを適用しています");
}
} // namespace

int main()
{
    try
    {
        check_mirrored_uv();
        check_selection();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}