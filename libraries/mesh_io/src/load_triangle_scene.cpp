#include <renderer/mesh_io/load_triangle_scene.hpp>

#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <optional>
#include <stdexcept>
#include <string>

namespace renderer::mesh_io
{
namespace 
{

scene::TriangleMesh read_mesh(const aiMesh& source)
{
    if(source.HasBones() || source.mNumAnimMeshes != 0)
    {
        throw std::runtime_error("Skinned meshes and morph targets are not supported");
    }

    scene::TriangleMesh mesh;

    // 頂点の登録
    mesh.positions.reserve(source.mNumVertices);
    for(unsigned int i = 0; i < source.mNumVertices; ++i)
    {
        const auto& p = source.mVertices[i];
        const auto& position = mesh.positions.emplace_back(
            static_cast<float>(p.x),
            static_cast<float>(p.y),
            static_cast<float>(p.z)
        );

        if(!cuda_render_math::is_all_finite(position))
        {
            throw std::runtime_error("Mesh contains a non-finite position");
        }
    }

    // 三角形の登録
    mesh.triangles.reserve(source.mNumFaces);
    for(unsigned int i = 0; i < source.mNumFaces; ++i)
    {
        const aiFace& face = source.mFaces[i];
        if(face.mNumIndices != 3) 
        {
            throw std::runtime_error("Expected a triangulated face");
        }
        mesh.triangles.reserve(source.mNumFaces);

        for(unsigned int j =0; j < 3; ++j)
        {
            // 頂点番号は頂点数より小さいはず
            if(face.mIndices[j] >= source.mNumVertices)
            {
                throw std::runtime_error("Face index is outside its mesh");
            }
        }
        mesh.triangles.push_back({
            face.mIndices[0], 
            face.mIndices[1], 
            face.mIndices[2] 
        });
    }

    return mesh;
}

cuda_render_math::affine_transform3f read_transform(const aiMatrix4x4& m)
{
    if (m.d1 != 0 || m.d2 != 0 || m.d3 != 0 || m.d4 != 1)
    {
        throw std::runtime_error("Mesh instance has a projective transform");
    }

    const aiMatrix4x4t<float> f(m);
    const cuda_render_math::affine_transform3f transform{
        {
            f.a1, f.a2, f.a3, 
            f.b1, f.b2, f.b3, 
            f.c1, f.c2, f.c3 
        },
        {   f.a4, f.b4, f.c4    }
    };

    // optix 上で float の逆行列を使うので，逆行列が定義できない変換を排除する
    cuda_render_math::affine_transform3f inverse;
    if (!cuda_render_math::try_inverse(transform, inverse))
    {
        throw std::runtime_error("Mesh instance transform cannot be inverted in float precision");
    }

    return transform;
}

void append_node(
    scene::TriangleScene& output,
    std::vector<std::optional<std::uint32_t>>& indices,
    const aiScene& imported,
    const aiNode& node,
    const aiMatrix4x4& parenet_to_world
)
{
    const auto to_world = parenet_to_world * node.mTransformation;
    for(unsigned int i = 0; i < node.mNumMeshes; ++i)
    {
        const auto source_index = node.mMeshes[i];
        const auto& source = *imported.mMeshes[source_index];

        if((source.mPrimitiveTypes & aiPrimitiveType_TRIANGLE) == 0) continue;

        auto& index = indices[source_index];
        if(!index)
        {
            index = static_cast<std::uint32_t>(output.meshes.size());
            output.meshes.push_back(read_mesh(source));
        }

        output.instances.push_back({*index, read_transform(to_world)});
    }

    for(unsigned int i = 0; i < node.mNumChildren; ++i)
    {
        append_node(output, indices, imported, *node.mChildren[i], to_world);
    }
}


} // namespace 


scene::TriangleScene load_triangle_scene(const std::filesystem::path& path)
{
    const auto utf8 = path.u8string();
    const std::string filename(utf8.begin(), utf8.end());
    
    Assimp::Importer importer;
    const auto* imported = importer.ReadFile(filename,
        aiProcess_Triangulate 
        | aiProcess_SortByPType 
        | aiProcess_JoinIdenticalVertices
    );
    
    try
    {
        if (!imported) throw std::runtime_error(importer.GetErrorString());
        if (!imported->mRootNode) throw std::runtime_error("Scene has no root node");

        scene::TriangleScene output;
        std::vector<std::optional<std::uint32_t>> indices(imported->mNumMeshes);
        
        append_node(output, indices, *imported, *imported->mRootNode, aiMatrix4x4{});
        if (output.instances.empty()) throw std::runtime_error("Scene has no triangle faces");
        
        return output;
    }
    catch (const std::runtime_error& error)
    {
        throw std::runtime_error("Model '" + filename + "': " + error.what());
    }
}

} // namespace renderer::mesh_io