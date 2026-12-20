#include <renderer/scene/tangent_space.hpp>

#include <mikktspace.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace renderer::scene
{
namespace
{
using namespace cuda_render_math;
using CornerTangents = std::array<vec4f, 3>;

struct MikkMesh
{
    const TriangleMesh& mesh;
    std::vector<vec3f> normals;
    std::vector<CornerTangents> corners;

    static MikkMesh& get(const SMikkTSpaceContext* context) noexcept
    {
        return *static_cast<MikkMesh*>(context->m_pUserData);
    }
};

std::vector<CornerTangents> generate_tangents(const TriangleMesh& mesh)
{
    // MikkTSpace は int に面番号と下位 2 bit のコーナー番号を格納する．
    constexpr auto max_face = (std::numeric_limits<int>::max)() >> 2;
    if (mesh.triangles.size() - 1 > static_cast<std::size_t>(max_face))
        throw std::length_error("Too many triangles for MikkTSpace: " + mesh.name);

    // 全頂点が一致すると MikkTSpace の空間ハッシュの幅が 0 になる．
    // 部分的に退化した面は残し，隣接面からの接線の継承を MikkTSpace に任せる．
    if (std::none_of(mesh.triangles.begin(), mesh.triangles.end(), [&](const auto& face) {
        return length_squared(geometric_normal(mesh, face)) > 0;
    }))
        throw std::invalid_argument("Tangent generation requires a nondegenerate triangle: " + mesh.name);

    MikkMesh input{mesh, {}, {}};
    // 法線のないメッシュは従来どおりフラットシェーディングとする．
    // コールバックは同じ法線を何度も要求するため，ここで単位化しておく．
    if (mesh.normals.empty())
    {
        input.normals.reserve(mesh.triangles.size());
        for (const auto& face : mesh.triangles)
            input.normals.push_back(geometric_normal(mesh, face));
    }
    else
    {
        input.normals.resize(mesh.normals.size());
        for (std::size_t i = 0; i < mesh.normals.size(); ++i)
            if (!try_normalize(mesh.normals[i], input.normals[i]))
                throw std::invalid_argument("Tangent generation requires nonzero normals: " + mesh.name);
    }

    // C のコールバック内ではメモリ確保もメッシュの変更も行わない．
    input.corners.resize(mesh.triangles.size());
    SMikkTSpaceInterface api{};
    api.m_getNumFaces = [](const SMikkTSpaceContext* c) {
        return static_cast<int>(MikkMesh::get(c).mesh.triangles.size());
    };
    api.m_getNumVerticesOfFace = [](const SMikkTSpaceContext*, int) { return 3; };
    api.m_getPosition = [](const SMikkTSpaceContext* c, float* out, int f, int v) {
        const auto& m = MikkMesh::get(c).mesh;
        const auto p = m.positions[m.triangles[f][v]];
        out[0] = p.x;
        out[1] = p.y;
        out[2] = p.z;
    };
    api.m_getNormal = [](const SMikkTSpaceContext* c, float* out, int f, int v) {
        const auto& data = MikkMesh::get(c);
        const auto& m = data.mesh;
        const auto n = data.normals[m.normals.empty() ? static_cast<std::uint32_t>(f) : m.triangles[f][v]];
        out[0] = n.x;
        out[1] = n.y;
        out[2] = n.z;
    };
    api.m_getTexCoord = [](const SMikkTSpaceContext* c, float* out, int f, int v) {
        const auto& m = MikkMesh::get(c).mesh;
        // Assimp の UV0 を使う．画像の行順に合わせる V 反転はテクスチャ参照時だけ行う．
        const auto uv = m.texcoords[m.triangles[f][v]];
        out[0] = uv.x;
        out[1] = uv.y;
    };
    api.m_setTSpaceBasic = [](const SMikkTSpaceContext* c, const float* t, float sign, int f, int v) {
        MikkMesh::get(c).corners[f][v] = {t[0], t[1], t[2], sign};
    };

    SMikkTSpaceContext context{&api, &input};
    if (!genTangSpaceDefault(&context))
        throw std::runtime_error("MikkTSpace failed: " + mesh.name);
    return std::move(input.corners);
}

bool same_tangent(vec4f a, vec4f b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

// 元の頂点番号を優先し，接線または符号が異なるコーナーだけを分離する．
// 追加の頂点も同じ元頂点・接線の組なら共有する．
void index_tangents(TriangleMesh& mesh, const std::vector<CornerTangents>& corners)
{
    constexpr auto none = (std::numeric_limits<std::uint32_t>::max)();
    const auto count = mesh.positions.size();
    std::vector<vec4f> tangents(count);
    struct Split { std::uint32_t source, next; vec4f tangent; };
    std::vector<Split> splits;
    std::vector<std::uint32_t> first;
    decltype(mesh.triangles) indices;

    for (std::size_t f = 0; f < mesh.triangles.size(); ++f)
    {
        for (std::size_t v = 0; v < 3; ++v)
        {
            const auto i = mesh.triangles[f][v];
            const auto t = corners[f][v];
            if (!is_all_finite(t) || t.w == 0)
                throw std::runtime_error("Invalid MikkTSpace result: " + mesh.name);
            if (tangents[i].w == 0)
            {
                tangents[i] = t;
                continue;
            }
            if (same_tangent(tangents[i], t)) continue;

            if (first.empty())
            {
                first.assign(count, none);
                indices = mesh.triangles;
            }
            auto j = first[i];
            while (j != none && !same_tangent(splits[j].tangent, t)) j = splits[j].next;
            if (j == none)
            {
                if (count + splits.size() >= none)
                    throw std::length_error("Tangent splits exceed the vertex index range");
                j = static_cast<std::uint32_t>(splits.size());
                splits.push_back({i, first[i], t});
                first[i] = j;
            }
            indices[f][v] = static_cast<std::uint32_t>(count + j);
        }
    }

    if (!splits.empty())
    {
        const auto size = count + splits.size();
        mesh.positions.reserve(size);
        mesh.texcoords.reserve(size);
        if (!mesh.normals.empty()) mesh.normals.reserve(size);
        tangents.reserve(size);
        for (const auto& split : splits)
        {
            mesh.positions.push_back(mesh.positions[split.source]);
            mesh.texcoords.push_back(mesh.texcoords[split.source]);
            if (!mesh.normals.empty()) mesh.normals.push_back(mesh.normals[split.source]);
            tangents.push_back(split.tangent);
        }
        mesh.triangles.swap(indices);
    }
    mesh.tangents = std::move(tangents);
}
} // namespace

void prepare_tangents(Scene& scene)
{
    for (const auto& instance : scene.geometry.instances)
    {
        const auto& material = scene.materials[instance.material_index];
        auto& mesh = scene.geometry.meshes[instance.mesh_index];
        bool needed = material.metallic_roughness && material.metallic_roughness->anisotropic();
        for (const auto& map : material.textures)
        {
            if (map.semantic != TextureSemantic::normal || material.normal_scale == 0.0f) continue;
            if (map.uv_set != 0 || !map.uses_untransformed_repeat_uv || mesh.texcoords.empty())
                throw std::invalid_argument("Normal mapping requires untransformed repeat UV0: " + instance.name);
            needed = true;
        }
        // 定数の異方性材質では，既存の接線があれば UV を必要としない
        if (!needed || !mesh.tangents.empty()) continue;
        if (mesh.texcoords.empty())
            throw std::invalid_argument("Anisotropy requires authored tangents or UV0: " + instance.name);
        index_tangents(mesh, generate_tangents(mesh));
    }
}
} // namespace renderer::scene