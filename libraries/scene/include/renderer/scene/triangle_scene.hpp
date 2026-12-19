#pragma once 

#include <cuda_render_math/affine_transform.hpp>

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace renderer::scene
{

//  ローカル座標で定義
struct TriangleMesh
{
    std::vector<cuda_render_math::vec3f> positions;         // 頂点位置
    std::vector<std::array<std::uint32_t, 3>> triangles;    // 頂点番号
    std::vector<cuda_render_math::vec3f> normals{};
    std::vector<cuda_render_math::vec2f> texcoords{};
    std::vector<cuda_render_math::vec4f> tangents{};        // w: 従法線の方向
    std::string name{};
};

struct MeshInstance
{
    std::uint32_t mesh_index{};                             // 同じシーン内の meshes 配列を参照する
    cuda_render_math::affine_transform3f object_to_world{}; // レイと法線の変換のため，シーン作成時には float で逆変換できる配置を指定
    std::uint32_t material_index{};
    std::string name{};
    bool uses_vertex_colors = false;
};

struct TriangleScene
{
    std::vector<TriangleMesh> meshes;
    std::vector<MeshInstance> instances;
};

// 頂点順で決まるメッシュ座標系の単位幾何法線を返す
// 面積がゼロの面ではゼロベクトルを返す
[[nodiscard]] inline cuda_render_math::vec3f geometric_normal(
    const TriangleMesh& mesh,
    const std::array<std::uint32_t, 3>& face
)
{
    using namespace cuda_render_math;
    const auto a = vector_cast<double>(mesh.positions.at(face[0]));
    const auto b = vector_cast<double>(mesh.positions.at(face[1]));
    const auto c = vector_cast<double>(mesh.positions.at(face[2]));
    vec3d normal{};
    static_cast<void>(try_normalize(cross(b - a, c - a), normal));
    return vector_cast<float>(normal);
}
} // namespace renderer::scene
