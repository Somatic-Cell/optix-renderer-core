#pragma once 

#include <cuda_render_math/affine_transform.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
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
    std::vector<cuda_render_math::vec4f> tangents{};        // xyz: 接線 T，従法線 B = w * cross(N, T)
    std::string name{};
};

struct MeshInstance
{
    std::uint32_t mesh_index{};                             // 同じシーン内の meshes 配列を参照する
    cuda_render_math::affine_transform3f object_to_world{}; // レイと法線の変換のため，シーン作成時には float で逆変換できる配置を指定
    std::uint32_t material_index{};
    std::string name{};
    bool uses_vertex_colors = false;
    bool flip_normal_y = false; // 画像の上下反転とは独立した，接空間の Y 成分の反転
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

inline void validate_triangle_scene(const TriangleScene& geometry)
{
    using namespace cuda_render_math;

    constexpr auto max_index =
        (std::numeric_limits<std::uint32_t>::max)();

    if (geometry.meshes.size() > max_index ||
        geometry.instances.size() > max_index)
    {
        throw std::invalid_argument(
            "Triangle scene exceeds the 32-bit index range");
    }

    for (std::size_t i = 0; i < geometry.meshes.size(); ++i)
    {
        const auto& mesh = geometry.meshes[i];
        const auto prefix = "meshes[" + std::to_string(i) + "]: ";

        if (mesh.positions.empty() || mesh.triangles.empty())
        {
            throw std::invalid_argument(
                prefix + "expected vertices and triangles");
        }

        if (mesh.positions.size() > max_index ||
            mesh.triangles.size() > max_index)
        {
            throw std::invalid_argument(
                prefix + "exceeds the 32-bit index range");
        }

        const auto validate_attribute = [&](const auto& values)
        {
            if (!values.empty() &&
                values.size() != mesh.positions.size())
            {
                throw std::invalid_argument(
                    prefix + "vertex attribute count differs from positions");
            }

            for (const auto& value : values)
            {
                if (!is_all_finite(value))
                {
                    throw std::invalid_argument(
                        prefix + "vertex attribute is not finite");
                }
            }
        };

        validate_attribute(mesh.positions);
        validate_attribute(mesh.normals);
        validate_attribute(mesh.texcoords);
        validate_attribute(mesh.tangents);

        for (const auto& face : mesh.triangles)
        {
            for (const auto vertex : face)
            {
                if (vertex >= mesh.positions.size())
                {
                    throw std::invalid_argument(
                        prefix + "triangle index is outside its mesh");
                }
            }
        }
    }

    for (std::size_t i = 0; i < geometry.instances.size(); ++i)
    {
        const auto& instance = geometry.instances[i];
        const auto prefix =
            "instances[" + std::to_string(i) + "]: ";

        if (instance.mesh_index >= geometry.meshes.size())
        {
            throw std::invalid_argument(
                prefix + "mesh index is outside the scene");
        }

        affine_transform3f inverse;
        if (!try_inverse(instance.object_to_world, inverse))
        {
            throw std::invalid_argument(
                prefix + "transform cannot be inverted in float precision");
        }
    }
}

} // namespace renderer::scene
