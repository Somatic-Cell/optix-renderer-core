#include <renderer/mesh_io/load_scene.hpp>
#include <renderer/mesh_io/load_triangle_scene.hpp>

#include <assimp/GltfMaterial.h>
#include <assimp/Importer.hpp>
#include <assimp/ObjMaterial.h>
#include <assimp/material.h>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::mesh_io
{
namespace 
{

using cuda_render_math::vec3f;

vec3f read_vector(const aiVector3D& v)
{
    const vec3f result{
        static_cast<float>(v.x), 
        static_cast<float>(v.y), 
        static_cast<float>(v.z)
    };
    
    if (!cuda_render_math::is_all_finite(result))
    {
        throw std::runtime_error("Mesh contains a non-finite vertex attribute");
    }

    return result;
}

scene::TriangleMesh read_mesh(const aiMesh& source)
{
    if(source.HasBones() || source.mNumAnimMeshes != 0)
    {
        throw std::runtime_error("Skinned meshes and morph targets are not supported");
    }

    if (!source.HasPositions())
    {
        throw std::runtime_error("Mesh has no vertices");
    } 

    if (source.mNumFaces == 0)
    {
        throw std::runtime_error("Mesh has no triangle faces");
    }


    scene::TriangleMesh mesh;

    mesh.name = source.mName.C_Str();

    // メッシュの情報を格納するバッファの確保
    mesh.positions.reserve(source.mNumVertices);

    if (source.HasNormals())
    {
        mesh.normals.reserve(source.mNumVertices);
    }

    if (source.HasTextureCoords(0)) 
    {
        mesh.texcoords.reserve(source.mNumVertices);
    }

    if (source.HasTangentsAndBitangents())
    {
        if (!source.HasNormals())
        {
            throw std::runtime_error("Tangents require vertex normals");
        } 
        mesh.tangents.reserve(source.mNumVertices);
    }

    for (unsigned int i = 0; i < source.mNumVertices; ++i)
    {
        mesh.positions.push_back(read_vector(source.mVertices[i]));

        if (source.HasNormals()) 
        {
            mesh.normals.push_back(read_vector(source.mNormals[i]));
        }

        if (source.HasTextureCoords(0))
        {
            const auto uv = read_vector(source.mTextureCoords[0][i]);
            mesh.texcoords.push_back({uv.x, uv.y});
        }
        
        if (source.HasTangentsAndBitangents())
        {
            const auto tangent = read_vector(source.mTangents[i]);
            const auto bitangent = read_vector(source.mBitangents[i]);
            const auto normal = mesh.normals.back();
            
            const float orientation = cuda_render_math::dot(cuda_render_math::cross(normal, tangent), bitangent);
            
            mesh.tangents.push_back({
                tangent.x, 
                tangent.y, 
                tangent.z, 
                orientation < 0 ? -1.0f : 1.0f
            });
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

void mark_unsupported(
    scene::Material& material, 
    const std::string& feature
)
{
    material.requires_override = true;
    if (!material.import_diagnostic.empty()) 
    {
        material.import_diagnostic += ", ";
    }
    material.import_diagnostic += feature;
}

scene::Material read_material(
    const aiMaterial& source, 
    const std::filesystem::path& source_file
)
{
    scene::Material material;
    material.source_file = source_file;
    aiString name;
    if (source.Get(AI_MATKEY_NAME, name) == AI_SUCCESS) 
    {
        material.name = name.C_Str();
    }

    aiColor4D base{
        material.reflectance.x, 
        material.reflectance.y, 
        material.reflectance.z, 
        1
    };

    if (source.Get(AI_MATKEY_BASE_COLOR, base) != AI_SUCCESS)
    {
        static_cast<void>(source.Get(AI_MATKEY_COLOR_DIFFUSE, base));
    }

    material.reflectance = {
        static_cast<float>(base.r), 
        static_cast<float>(base.g), 
        static_cast<float>(base.b)
    };

    aiColor3D emission{};
    static_cast<void>(source.Get(AI_MATKEY_COLOR_EMISSIVE, emission));
    
    ai_real emission_scale = 1;
    static_cast<void>(source.Get(AI_MATKEY_EMISSIVE_INTENSITY, emission_scale));
    
    material.emission = {
        static_cast<float>(emission.r * emission_scale),
        static_cast<float>(emission.g * emission_scale), 
        static_cast<float>(emission.b * emission_scale)
    };

    int two_sided = 0;
    static_cast<void>(source.Get(AI_MATKEY_TWOSIDED, two_sided));
    material.two_sided_emission = two_sided != 0;

    // Lambert に一致する定数成分だけを直接評価できる．PBR は metallic=0 でも鏡面項をもつ
    int shading = aiShadingMode_Gouraud;
    static_cast<void>(source.Get(AI_MATKEY_SHADING_MODEL, shading));
    if (shading != aiShadingMode_Flat 
        && shading != aiShadingMode_Gouraud
        && shading != aiShadingMode_Phong 
        && shading != aiShadingMode_Blinn
    )
    {
        mark_unsupported(material, "BSDF model " + std::to_string(shading));
    }

    ai_real metallic = 0;
    
    const bool has_metallic = source.Get(AI_MATKEY_METALLIC_FACTOR, metallic) == AI_SUCCESS;
    if (has_metallic)
    {
        mark_unsupported(material, "metallic-roughness material");
    }

    ai_real roughness = 0;
    if (source.Get(AI_MATKEY_ROUGHNESS_FACTOR, roughness) == AI_SUCCESS
        && !has_metallic
    )
    {
        mark_unsupported(material, "roughness material");
    }

    // Assimp は OBJ の illum > 2 を Gouraud に置き換えるため，元の値も確認する．
    int illumination = -1;
    static_cast<void>(source.Get(AI_MATKEY_OBJ_ILLUM, illumination));
    
    if (illumination > 2)
    {
        mark_unsupported(material, "OBJ illumination model " + std::to_string(illumination));
    
    } 

    aiColor3D specular{};
    if (source.Get(AI_MATKEY_COLOR_SPECULAR, specular) == AI_SUCCESS
        && illumination != 1
        && (specular.r != 0 || specular.g != 0 || specular.b != 0)
    )
    {
        mark_unsupported(material, "specular reflection");
    }

    ai_real clearcoat = 0;
    if (source.Get(AI_MATKEY_CLEARCOAT_FACTOR, clearcoat) == AI_SUCCESS && clearcoat != 0)
    {
        mark_unsupported(material, "clearcoat");
    }

    ai_real reflectivity = 0;
    if (source.Get(AI_MATKEY_REFLECTIVITY, reflectivity) == AI_SUCCESS && reflectivity != 0)
    {
        mark_unsupported(material, "reflection");
    }

    aiColor3D sheen{};
    if (source.Get(AI_MATKEY_SHEEN_COLOR_FACTOR, sheen) == AI_SUCCESS
        && (sheen.r != 0 || sheen.g != 0 || sheen.b != 0)
    )
    {
        mark_unsupported(material, "sheen");
    }

    ai_real opacity = 1;
    static_cast<void>(source.Get(AI_MATKEY_OPACITY, opacity));

    aiString alpha_mode;
    const bool has_alpha_mode = source.Get(AI_MATKEY_GLTF_ALPHAMODE, alpha_mode) == AI_SUCCESS;

    if (base.a != 1 
        || opacity != 1 
        || (has_alpha_mode && std::string(alpha_mode.C_Str()) != "OPAQUE")
    )
    {
        mark_unsupported(material, "opacity or alpha masking");
    }

    ai_real transmission = 0;
    
    if (source.Get(AI_MATKEY_TRANSMISSION_FACTOR, transmission) == AI_SUCCESS && transmission != 0)
    {
        mark_unsupported(material, "transmission");
    }

    ai_real transparency = 0;
    if (source.Get(AI_MATKEY_TRANSPARENCYFACTOR, transparency) == AI_SUCCESS && transparency != 0)
    {
        mark_unsupported(material, "transparency");
    }

    // Assimp は glTF の同じ画像を BASE_COLOR と DIFFUSE の両方に登録する
    const auto base_color_type = source.GetTextureCount(aiTextureType_BASE_COLOR) != 0
        ? aiTextureType_BASE_COLOR : aiTextureType_DIFFUSE;
    for (unsigned int type_index = 1; type_index <= AI_TEXTURE_TYPE_MAX; ++type_index)
    {
        const auto type = static_cast<aiTextureType>(type_index);
        for (unsigned int i = 0; i < source.GetTextureCount(type); ++i)
        {
            aiString texture;
            unsigned int uv_set = 0;
            aiTextureMapping mapping = aiTextureMapping_UV;
            aiTextureMapMode wrap[3]{aiTextureMapMode_Wrap, aiTextureMapMode_Wrap, aiTextureMapMode_Wrap};
            if (source.GetTexture(type, i, &texture, &mapping, &uv_set, nullptr, nullptr, wrap) != AI_SUCCESS)
            {
                throw std::runtime_error("Cannot read a material texture reference");
            }

            aiUVTransform transform;
            const bool repeat_uv = mapping == aiTextureMapping_UV
                && wrap[0] == aiTextureMapMode_Wrap && wrap[1] == aiTextureMapMode_Wrap
                && source.Get(AI_MATKEY_UVTRANSFORM(type, i), transform) != AI_SUCCESS;
            material.textures.push_back({aiTextureTypeToString(type), texture.C_Str(), uv_set,
                type == base_color_type, repeat_uv});
        }
    }

    if (!material.textures.empty()) 
    {
        mark_unsupported(material, "textures");
    }
    return material;
}

void append_node(
    scene::Scene& output,
    std::vector<std::optional<std::uint32_t>>& indices,
    const aiScene& imported,
    const aiNode& node,
    const aiMatrix4x4& parent_to_world,
    bool include_materials
)
{
    const auto to_world = parent_to_world * node.mTransformation;

    for (unsigned int i = 0; i < node.mNumMeshes; ++i)
    {
        const auto source_index = node.mMeshes[i];

        if (source_index >= imported.mNumMeshes || !imported.mMeshes[source_index])
        {
            throw std::runtime_error("Node references an unknown mesh");
        }

        const auto& source = *imported.mMeshes[source_index];
        
        if ((source.mPrimitiveTypes & aiPrimitiveType_TRIANGLE) == 0)
        {
            continue;
        }

        // メッシュの登録
        auto& index = indices[source_index];
        if (!index)
        {
            if (output.geometry.meshes.size() >= (std::numeric_limits<std::uint32_t>::max)())
            {
                throw std::runtime_error("Scene exceeds the 32-bit mesh index range");
            }

            index = static_cast<std::uint32_t>(output.geometry.meshes.size());
            
            output.geometry.meshes.push_back(read_mesh(source));
        }

        // マテリアルの登録
        const auto material = include_materials ? source.mMaterialIndex : 0;
        if (material >= output.materials.size())
        {
            throw std::runtime_error("Mesh references an unknown material");
        }

        if (output.geometry.instances.size() >= (std::numeric_limits<std::uint32_t>::max)())
        {
            throw std::runtime_error("Scene exceeds the 32-bit instance index range");
        }

        output.geometry.instances.push_back({
            *index, 
            read_transform(to_world), 
            material, 
            node.mName.C_Str(),
            include_materials && source.HasVertexColors(0)
        });

    }
    for (unsigned int i = 0; i < node.mNumChildren; ++i)
    {
        if (!node.mChildren[i]) 
        {
            throw std::runtime_error("Scene contains an empty node");
        }
        append_node(
            output, 
            indices, 
            imported, 
            *node.mChildren[i], 
            to_world, 
            include_materials
        );
    }
}

scene::Scene load_scene_impl(
    const std::filesystem::path& path, 
    bool include_materials
)
{
    const auto utf8 = path.u8string();
    const std::string filename(utf8.begin(), utf8.end());
    Assimp::Importer importer;
    const auto* imported = importer.ReadFile(
        filename,
        aiProcess_Triangulate | aiProcess_SortByPType | aiProcess_JoinIdenticalVertices
    );
    
    try
    {
        if (!imported) 
        {
            throw std::runtime_error(importer.GetErrorString());
        }

        if (!imported->mRootNode) 
        {
            throw std::runtime_error("Scene has no root node");
        }

        scene::Scene output;
        if (include_materials && imported->mNumMaterials != 0)
        {
            const auto source_file = std::filesystem::absolute(path).lexically_normal();
            output.materials.clear();
            output.materials.reserve(imported->mNumMaterials);
            for (unsigned int i = 0; i < imported->mNumMaterials; ++i)
            {
                if (!imported->mMaterials[i])
                {
                    throw std::runtime_error("Scene contains an empty material");
                } 
                output.materials.push_back(read_material(*imported->mMaterials[i], source_file));
            }
        }
        if (include_materials)
        {
            output.unimported_light_count = imported->mNumLights;
        }

        std::vector<std::optional<std::uint32_t>> indices(imported->mNumMeshes);
        append_node(
            output, 
            indices, 
            *imported, 
            *imported->mRootNode, 
            aiMatrix4x4{}, 
            include_materials
        );

        if (output.geometry.instances.empty()) 
        {
            throw std::runtime_error("Scene has no triangle faces");
        }

        // 配列と参照は読み込み時に検査済み．全体の再走査は renderer の公開入口で行う．
        return output;
    }
    catch (const std::exception& error)
    {
        throw std::runtime_error("Model '" + filename + "': " + error.what());
    }
}


} // namespace 

scene::TriangleScene load_triangle_scene(const std::filesystem::path& path)
{
    return load_scene_impl(path, false).geometry;
}

scene::Scene load_scene(const std::filesystem::path& path)
{
    return load_scene_impl(path, true);
}


} // namespace renderer::mesh_io