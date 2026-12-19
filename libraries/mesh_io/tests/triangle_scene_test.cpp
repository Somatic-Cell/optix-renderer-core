#include <renderer/mesh_io/load_triangle_scene.hpp>

#include <iostream>
#include <stdexcept>
#include <string_view>

namespace
{
namespace mesh_io = renderer::mesh_io;
const std::filesystem::path data_directory(u8"" RENDERER_MESH_TEST_DATA);

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void check_quad()
{
    const auto scene = mesh_io::load_triangle_scene(data_directory / "quad.obj");
    require(scene.meshes.size() == 1 && scene.instances.size() == 1,
        "点と線を除いたメッシュが一つ必要です");
    const auto& mesh = scene.meshes.at(scene.instances[0].mesh_index);
    require(mesh.positions.size() == 4 && mesh.triangles.size() == 2,
        "四角形が 2 枚の三角形に変換されていません");
    for (const auto& face : mesh.triangles)
    {
        const auto& a = mesh.positions.at(face[0]);
        const auto& b = mesh.positions.at(face[1]);
        const auto& c = mesh.positions.at(face[2]);
        require(cuda_render_math::cross(b - a, c - a).z == 2,
            "四角形の三角形分割が正しくありません");
    }
}

void check_instances()
{
    const auto scene = mesh_io::load_triangle_scene(data_directory / "instances.gltf");
    require(scene.meshes.size() == 1 && scene.instances.size() == 2,
        "二つの配置で同じ形状を共有できていません");
    const auto& mesh = scene.meshes.front();
    require(mesh.positions.size() == 3 && mesh.triangles.size() == 1,
        "同じ三角形の頂点が複製されています");
    const auto& face = mesh.triangles.front();
    const auto& a = mesh.positions.at(face[0]);
    const auto& b = mesh.positions.at(face[1]);
    const auto& c = mesh.positions.at(face[2]);
    require(cuda_render_math::cross(b - a, c - a).z == 1, "ローカル座標での面の向きが違います");
    bool found_first = false;
    bool found_mirrored = false;
    for (const auto& instance : scene.instances)
    {
        require(instance.mesh_index == 0, "配置が共有メッシュを参照していません");
        const auto& transform = instance.object_to_world;
        const auto wa = cuda_render_math::transform_point(transform, a);
        const auto wb = cuda_render_math::transform_point(transform, b);
        const auto wc = cuda_render_math::transform_point(transform, c);
        const auto sum = wa + wb + wc;
        const float twice_area = cuda_render_math::cross(wb - wa, wc - wa).z;
        found_first |= sum.x == 23 && sum.y == -2 && twice_area == 2;
        found_mirrored |= sum.x == 1 && sum.y == -5 && twice_area == -2;
    }
    require(found_first && found_mirrored, "親子の変換または鏡映が失われています");
}

void check_missing_file()
{
    try
    {
        static_cast<void>(mesh_io::load_triangle_scene(data_directory / "missing.obj"));
    }
    catch (const std::runtime_error& error)
    {
        require(std::string_view(error.what()).find("missing.obj") != std::string_view::npos,
            "モデルのエラーに入力ファイル名が含まれていません");
        return;
    }
    throw std::runtime_error("存在しないモデルを読み込めてしまいました");
}
} // namespace

int main()
{
    try
    {
        check_quad();
        check_instances();
        check_missing_file();
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
