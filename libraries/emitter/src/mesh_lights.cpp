#include <renderer/emitter/sampling/mesh_light.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::emitter
{
namespace
{
// 光源選択のためのエイリアステーブルの作成
std::vector<AliasEntry> make_alias(
    const std::vector<double>& weights  // 各光源の重要度 (重要度の定義の仕方はいろいろ)
)
{
    const auto count = static_cast<std::uint32_t>(weights.size());
    const double sum = std::accumulate(weights.begin(), weights.end(), 0.0);
    
    // 確率分布として不適
    if (!(sum > 0.0) || !std::isfinite(sum))
    {
        throw std::invalid_argument("Emissive mesh instance has no finite positive surface area");
    }

    std::vector<AliasEntry> result(count);
    std::vector<double> scaled(count);
    std::vector<std::uint32_t> small, large;
    
    for (std::uint32_t i = 0; i < count; ++i)
    {
        scaled[i] = (weights[i] / sum) * count;
        (scaled[i] < 1.0 ? small : large).push_back(i);
        result[i].alternate = i;
    }

    while (!small.empty() && !large.empty())
    {
        const auto s = small.back(); small.pop_back();
        const auto l = large.back(); large.pop_back();
        
        // 32 bit の選択を使い，小さい面も最低一つの整数区間を持たせる
        const double cutoff = std::floor(scaled[s] * 4294967296.0);
        
        result[s].cutoff = weights[s] == 0.0 ? 0u : static_cast<std::uint32_t>(
            std::clamp(cutoff, 1.0, 4294967295.0));
        
        result[s].alternate = l;
        scaled[l] -= 1.0 - scaled[s];
        (scaled[l] < 1.0 ? small : large).push_back(l);
    }

    return result;
}

std::vector<float> make_area_pdfs(
    const std::vector<AliasEntry>& entries, 
    const std::vector<double>& areas
)
{
    const auto count = static_cast<std::uint32_t>(entries.size());

    constexpr std::uint64_t coin_count = std::uint64_t{1} << 32;

    std::vector<std::uint64_t> outcomes(count, 0);

    // 各三角形が選択される整数区間の大きさを集計する
    for (std::uint32_t i = 0; i < count; ++i)
    {
        const auto& e = entries[i];

        outcomes[i] += e.cutoff;
        outcomes[e.alternate] += coin_count - e.cutoff;
    }

    const double inv_total = 1.0 / (static_cast<double>(count) * coin_count);

    std::vector<float> result(count);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        if (areas[i] == 0.0) 
        {
            continue;
        }

        const double density = (static_cast<double>(outcomes[i]) * inv_total) / areas[i];

        // subnormal の逆数や GPU の flush-to-zero に依存しない範囲を準備時に確認する
        if (
            !(density >= (std::numeric_limits<float>::min)())
            || density > (std::numeric_limits<float>::max)()
        )
        {
            throw std::invalid_argument("Emissive triangle " + std::to_string(i)
                + ": area PDF is outside the positive normal float range");
        }

        result[i] = static_cast<float>(density);
    }

    return result;
}

} // namespace

std::vector<PreparedMeshLight> prepare_mesh_lights(const scene::Scene& scene)
{
    using namespace cuda_render_math;
    if (!std::in_range<std::uint32_t>(scene.geometry.instances.size()))
    {
        throw std::length_error("Too many scene instances for mesh light indexing");
    }

    std::vector<PreparedMeshLight> result;
    for (std::size_t i = 0; i < scene.geometry.instances.size(); ++i)
    {
        const auto& instance = scene.geometry.instances[i];

        if (instance.material_index >= scene.materials.size())
        {
            throw std::invalid_argument("Mesh light instance has an invalid material index");
        }

        const auto emission = scene.materials[instance.material_index].emission;
        
        if (!is_all_finite(emission) || emission.x < 0 || emission.y < 0 || emission.z < 0)
        {
            throw std::invalid_argument("Mesh light emission must be finite and nonnegative");
        }

        if (emission.x == 0.0f && emission.y == 0.0f && emission.z == 0.0f) 
        {
            continue;
        }

        if (instance.mesh_index >= scene.geometry.meshes.size())
        {
            throw std::invalid_argument("Mesh light instance has an invalid mesh index");
        }

        const auto& mesh = scene.geometry.meshes[instance.mesh_index];
        
        if (!std::in_range<std::uint32_t>(mesh.triangles.size()))
        {
            throw std::length_error("Too many triangles for mesh light indexing");
        }

        const auto& m = instance.object_to_world.linear;
        
        const auto transform_edge = [&m](vec3d e)
        {
            return vec3d{
                m(0, 0) * e.x + m(0, 1) * e.y + m(0, 2) * e.z,
                m(1, 0) * e.x + m(1, 1) * e.y + m(1, 2) * e.z,
                m(2, 0) * e.x + m(2, 1) * e.y + m(2, 2) * e.z};
        };
        
        PreparedMeshLight light;
        light.instance_index = static_cast<std::uint32_t>(i);
        std::vector<double> areas;
        areas.reserve(mesh.triangles.size());
        
        for (const auto& face : mesh.triangles)
        {
            if (face[0] >= mesh.positions.size() 
                || face[1] >= mesh.positions.size()
                || face[2] >= mesh.positions.size()
            )
            {
                throw std::invalid_argument("Emissive triangle has an invalid vertex index");
            }

            const auto a = vector_cast<double>(mesh.positions[face[0]]);
            const auto b = vector_cast<double>(mesh.positions[face[1]]);
            const auto c = vector_cast<double>(mesh.positions[face[2]]);

            const auto oriented_area = cross(transform_edge(b - a), transform_edge(c - a));
            const double area = 0.5 * length(oriented_area);

            if (!std::isfinite(area)) 
            {
                throw std::invalid_argument("Emissive triangle area is not finite");
            }

            areas.push_back(area);
        }

        light.triangles = make_alias(areas);
        light.area_pdfs = make_area_pdfs(light.triangles, areas);
        result.push_back(std::move(light));
    }
    return result;
}
} // namespace renderer::emitter
