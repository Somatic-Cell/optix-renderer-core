#include "read_material.hpp"

#include <assimp/GltfMaterial.h>
#include <assimp/ObjMaterial.h>
#include <assimp/material.h>
#include <assimp/scene.h>

#include <stdexcept>
#include <string_view>
#include <utility>

namespace renderer::mesh_io::detail
{
namespace
{
using scene::TextureChannel;
using scene::TextureSemantic;

bool has_identity_uv_transform(const aiMaterial& source, aiTextureType type, unsigned int index)
{
    // FBX では恒等変換もプロパティとして登録される．
    aiUVTransform transform;
    if (source.Get(AI_MATKEY_UVTRANSFORM(type, index), transform) != AI_SUCCESS)
        return true;

    return transform.mTranslation.x == 0 && transform.mTranslation.y == 0
        && transform.mScaling.x == 1 && transform.mScaling.y == 1
        && transform.mRotation == 0;
}

scene::TextureReference read_texture(
    const aiScene& imported,
    const aiMaterial& source,
    aiTextureType type,
    unsigned int index
)
{
    aiString name;
    unsigned int uv_set = 0;
    aiTextureMapping mapping = aiTextureMapping_UV;
    aiTextureMapMode wrap[3]{aiTextureMapMode_Wrap, aiTextureMapMode_Wrap, aiTextureMapMode_Wrap};
    if (source.GetTexture(type, index, &name, &mapping, &uv_set, nullptr, nullptr, wrap) != AI_SUCCESS)
        throw std::runtime_error("Cannot read a material texture reference");

    scene::TextureReference texture;
    texture.source = name.C_Str();
    texture.uv_set = uv_set;
    texture.uses_untransformed_repeat_uv = mapping == aiTextureMapping_UV
        && wrap[0] == aiTextureMapMode_Wrap && wrap[1] == aiTextureMapMode_Wrap
        && has_identity_uv_transform(source, type, index);

    // FBX の埋め込み画像は *0 などの番号以外にファイル名で参照されることもある．
    texture.embedded = imported.GetEmbeddedTexture(name.C_Str()) != nullptr;
    return texture;
}

TextureSemantic texture_semantic(aiTextureType type)
{
    switch (type)
    {
    case aiTextureType_BASE_COLOR:
    case aiTextureType_DIFFUSE:           return TextureSemantic::base_color;
    case aiTextureType_NORMALS:           return TextureSemantic::normal;
    case aiTextureType_NORMAL_CAMERA:     return TextureSemantic::normal_camera;
    case aiTextureType_HEIGHT:            return TextureSemantic::height;
    case aiTextureType_METALNESS:         return TextureSemantic::metallic;
    case aiTextureType_DIFFUSE_ROUGHNESS: return TextureSemantic::roughness;
    case aiTextureType_OPACITY:           return TextureSemantic::opacity;
    case aiTextureType_EMISSION_COLOR:
    case aiTextureType_EMISSIVE:          return TextureSemantic::emission;
    default:                              return TextureSemantic::other;
    }
}

void read_textures(const aiScene& imported, const aiMaterial& source, scene::Material& material)
{
    const bool has_base_color = source.GetTextureCount(aiTextureType_BASE_COLOR) != 0;
    const bool packed = source.GetTextureCount(aiTextureType_GLTF_METALLIC_ROUGHNESS) != 0;

    for (unsigned int t = 1; t <= AI_TEXTURE_TYPE_MAX; ++t)
    {
        const auto type = static_cast<aiTextureType>(t);
        // Assimp の互換用スロットから同じ用途を二重に取り込まない．
        if (has_base_color && type == aiTextureType_DIFFUSE) continue;
        if (packed && (type == aiTextureType_METALNESS || type == aiTextureType_DIFFUSE_ROUGHNESS))
            continue;

        const auto count = source.GetTextureCount(type);
        for (unsigned int i = 0; i < count; ++i)
        {
            auto texture = read_texture(imported, source, type, i);
            if (type == aiTextureType_GLTF_METALLIC_ROUGHNESS)
            {
                // glTF 固有の配置をここで解消する．独立したスカラー画像の既定値は R．
                texture.semantic = TextureSemantic::metallic;
                texture.channel = TextureChannel::blue;
                material.textures.push_back(texture);
                texture.semantic = TextureSemantic::roughness;
                texture.channel = TextureChannel::green;
            }
            else
            {
                texture.semantic = texture_semantic(type);
            }
            material.textures.push_back(std::move(texture));
        }
    }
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

void read_metallic_roughness(const aiMaterial& source, scene::Material& material)
{
    // 係数未指定のマップには 1 を掛ける．明示された 0 は上書きしない．
    ai_real metallic = 0;
    ai_real roughness = 1;
    const bool has_metallic = source.Get(AI_MATKEY_METALLIC_FACTOR, metallic) == AI_SUCCESS;
    const bool has_roughness = source.Get(AI_MATKEY_ROUGHNESS_FACTOR, roughness) == AI_SUCCESS;
    const bool metallic_map = source.GetTextureCount(aiTextureType_METALNESS) != 0
        || source.GetTextureCount(aiTextureType_GLTF_METALLIC_ROUGHNESS) != 0;
    const bool roughness_map = source.GetTextureCount(aiTextureType_DIFFUSE_ROUGHNESS) != 0;
    if (has_metallic || has_roughness || metallic_map || roughness_map)
    {
        if (!has_metallic && metallic_map) metallic = 1;
        material.metallic_roughness = scene::MetallicRoughness{
            static_cast<float>(metallic), static_cast<float>(roughness)
        };
        mark_unsupported(material, has_metallic || metallic_map
            ? "metallic-roughness material" : "roughness material");
    }
}

void read_alpha(const aiMaterial& source, ai_real base_alpha, scene::Material& material)
{
    // glTF では基底色の A と OPACITY は同じ値なので，一度だけ採用する．
    ai_real opacity = base_alpha;
    static_cast<void>(source.Get(AI_MATKEY_OPACITY, opacity));
    material.alpha = static_cast<float>(opacity);
    aiString alpha_mode;
    if (source.Get(AI_MATKEY_GLTF_ALPHAMODE, alpha_mode) == AI_SUCCESS)
    {
        const std::string_view mode(alpha_mode.C_Str());
        if (mode == "MASK") material.alpha_mode = scene::AlphaMode::mask;
        else if (mode == "BLEND") material.alpha_mode = scene::AlphaMode::blend;
        else if (mode != "OPAQUE") mark_unsupported(material, "unknown alpha mode");

        ai_real cutoff = 0.5f;
        static_cast<void>(source.Get(AI_MATKEY_GLTF_ALPHACUTOFF, cutoff));
        material.alpha_cutoff = static_cast<float>(cutoff);
    }
    else if (opacity != 1 || source.GetTextureCount(aiTextureType_OPACITY) != 0)
    {
        // しきい値の指定がない透過材質を二値マスクと仮定しない．
        material.alpha_mode = scene::AlphaMode::blend;
    }
    if (base_alpha != 1 || opacity != 1 || material.alpha_mode != scene::AlphaMode::opaque)
        mark_unsupported(material, "opacity or alpha masking");
}

} // namespace

scene::Material read_material(
    const aiScene& imported,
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
    material.double_sided = two_sided != 0;
    material.two_sided_emission = material.double_sided;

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

    read_metallic_roughness(source, material);

    ai_real normal_scale = 1;
    if (source.Get(AI_MATKEY_GLTF_TEXTURE_SCALE(aiTextureType_NORMALS, 0), normal_scale) != AI_SUCCESS)
        static_cast<void>(source.Get(AI_MATKEY_OBJ_BUMPMULT_NORMALS(0), normal_scale));
    material.normal_scale = static_cast<float>(normal_scale);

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

    read_alpha(source, base.a, material);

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

    read_textures(imported, source, material);
    if (!material.textures.empty())
    {
        mark_unsupported(material, "textures");
    }
    return material;
}

} // namespace renderer::mesh_io::detail