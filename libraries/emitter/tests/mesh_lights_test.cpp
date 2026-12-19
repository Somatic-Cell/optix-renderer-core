#include <renderer/emitter/diffuse_emission.hpp>
#include <renderer/emitter/sampling/mesh_light.hpp>
#include <cuda_sampling/random/pcg32.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
using namespace renderer;
using cuda_render_math::vec3f;
constexpr std::uint64_t coin_count = std::uint64_t{1} << 32;
constexpr auto max_coin = (std::numeric_limits<std::uint32_t>::max)();

void require(bool condition, std::string_view message)
{
    if (!condition) throw std::runtime_error(std::string(message));
}

void near(double actual, double expected, double tolerance, std::string_view message)
{
    require(std::isfinite(actual) && std::abs(actual - expected) <= tolerance, message);
}

template<class Operation>
void invalid(Operation operation, std::string_view context)
{
    try { operation(); }
    catch (const std::invalid_argument& error)
    {
        require(std::string_view(error.what()).find(context) != std::string_view::npos,
            "Validation error must identify the rejected scene feature");
        return;
    }
    throw std::runtime_error("Expected invalid_argument: " + std::string(context));
}

void triangle(scene::TriangleMesh& mesh, vec3f a, vec3f b, vec3f c)
{
    const auto first = static_cast<std::uint32_t>(mesh.positions.size());
    mesh.positions.insert(mesh.positions.end(), {a, b, c});
    mesh.triangles.push_back({first, first + 1, first + 2});
}

scene::Scene emitting_scene(scene::TriangleMesh mesh)
{
    scene::Scene result;
    result.materials[0].name = "panel";
    result.materials[0].emission = {4.0f, 2.0f, 1.0f};
    result.geometry.meshes.push_back(std::move(mesh));
    result.geometry.instances.push_back({0, {}});
    return result;
}

// 全列について coin の整数区間を数える．生成時の理想面積比ではなく，
// sample_alias が実際に返す離散分布を数え，保存された面積密度との対応を確認する．
std::vector<double> check_exact_distribution(const emitter::PreparedMeshLight& light,
    std::span<const double> areas)
{
    const auto count = static_cast<std::uint32_t>(light.triangles.size());
    require(count != 0 && light.area_pdfs.size() == count && areas.size() == count,
        "Light table dimensions");
    std::vector<std::uint64_t> outcome_count(count);
    for (std::uint32_t column = 0; column < count; ++column)
    {
        const auto& entry = light.triangles[column];
        require(entry.alternate < count, "Alias must refer to an existing triangle");
        if (entry.alternate == column)
        {
            outcome_count[column] += coin_count;
            for (const auto coin : {0u, entry.cutoff, max_coin})
                require(emitter::sample_alias(light.triangles.data(), column, coin) == column,
                    "Self alias must select its column for every coin");
        }
        else
        {
            outcome_count[column] += entry.cutoff;
            outcome_count[entry.alternate] += coin_count - entry.cutoff;
            if (entry.cutoff > 0)
            {
                require(emitter::sample_alias(light.triangles.data(), column, 0) == column,
                    "Positive interval includes the zero coin");
                require(emitter::sample_alias(light.triangles.data(), column, entry.cutoff - 1) == column,
                    "Last coin below cutoff must select the column");
            }
            require(emitter::sample_alias(light.triangles.data(), column, entry.cutoff) == entry.alternate,
                "Coin equal to cutoff must select the alternate");
            require(emitter::sample_alias(light.triangles.data(), column, max_coin) == entry.alternate,
                "Largest coin must select the alternate");
        }
    }
    std::uint64_t total = 0;
    std::vector<double> probabilities(count);
    for (std::uint32_t i = 0; i < count; ++i)
    {
        total += outcome_count[i];
        const double expected = static_cast<double>(outcome_count[i])
            / (static_cast<double>(count) * coin_count);
        probabilities[i] = expected;
        require((outcome_count[i] > 0) == (areas[i] > 0),
            "Sampling support must include every positive area and no zero area");
        if (areas[i] > 0)
        {
            const double expected_pdf = expected / areas[i];
            near(light.area_pdfs[i], expected_pdf,
                expected_pdf * 2 * std::numeric_limits<float>::epsilon(),
                "Stored float area PDF must match the integer distribution within rounding error");
            require(std::isnormal(light.area_pdfs[i]) && light.area_pdfs[i] > 0,
                "Positive sampling support requires a positive normal float PDF");
        }
        else require(light.area_pdfs[i] == 0, "Zero-area face has zero PDF");
    }
    require(total == static_cast<std::uint64_t>(count) * coin_count,
        "Alias distribution must conserve all coin outcomes");
    return probabilities;
}

void test_area_distribution()
{
    scene::TriangleMesh mesh;
    triangle(mesh, {}, {1, 0, 0}, {0, 1, 0});
    triangle(mesh, {}, {2, 0, 0}, {0, 1, 0});
    triangle(mesh, {}, {2, 0, 0}, {0, 3, 0});
    triangle(mesh, {}, {1, 0, 0}, {2, 0, 0});
    const auto lights = emitter::prepare_mesh_lights(emitting_scene(std::move(mesh)));
    require(lights.size() == 1 && lights[0].instance_index == 0, "One emissive placement");
    const auto& light = lights[0];
    const std::array expected_areas{0.5, 1.0, 3.0, 0.0};
    const auto probabilities = check_exact_distribution(light, expected_areas);
    for (std::size_t i = 0; i < expected_areas.size(); ++i)
    {
        near(probabilities[i], expected_areas[i] / 4.5, 1e-9,
            "Area-proportional PMF differs only by integer quantization");
    }
    require(probabilities[3] == 0.0, "Degenerate face has zero PMF");

    // 固定 seed の統合確認．整数の列選択と alias 判定に独立の乱数を渡す．
    cuda_sampling::pcg32 random{0x653b4d81u, 17};
    constexpr std::uint32_t sample_count = 250000;
    std::array<std::uint32_t, 4> observed{};
    for (std::uint32_t i = 0; i < sample_count; ++i)
    {
        const auto column = emitter::uniform_index(random, 4);
        ++observed[emitter::sample_alias(light.triangles.data(), column, random.next_uint32())];
    }
    for (std::size_t i = 0; i < observed.size(); ++i)
    {
        const double p = probabilities[i];
        const double sigma = std::sqrt(sample_count * p * (1.0 - p));
        near(observed[i], sample_count * p, 7.0 * sigma + 1.0,
            "Empirical selection must agree with the recorded PMF");
    }
    require(observed[3] == 0, "Zero-area face must never be sampled");
}

void test_small_positive_area()
{
    scene::TriangleMesh mesh;
    triangle(mesh, {}, {1, 0, 0}, {0, 1, 0});
    triangle(mesh, {}, {1e-12f, 0, 0}, {0, 1e-12f, 0});
    triangle(mesh, {}, {}, {});
    const auto light = emitter::prepare_mesh_lights(emitting_scene(std::move(mesh))).at(0);
    const std::array areas{0.5, 0.5 * static_cast<double>(1e-12f) * 1e-12f, 0.0};
    const auto probabilities = check_exact_distribution(light, areas);
    require(probabilities[1] > 0, "Tiny face keeps positive sampling support");
    near(probabilities[1], 1.0 / (3.0 * coin_count), 0.0,
        "Sub-integer ideal probability must be represented by one coin outcome");
    require(probabilities[1] > areas[1] / areas[0] * 1e6,
        "Recorded PMF must include the quantization adjustment instead of the ideal area ratio");
}

void test_instance_areas_and_emission()
{
    scene::TriangleMesh mesh;
    triangle(mesh, {}, {1, 0, 0}, {0, 1, 0}); // XY
    triangle(mesh, {}, {0, 1, 0}, {0, 0, 1}); // YZ
    triangle(mesh, {}, {0, 0, 1}, {1, 0, 0}); // ZX
    auto scene = emitting_scene(std::move(mesh));
    scene.materials.push_back({.name = "off"});
    scene.geometry.instances[0].object_to_world.translation = {-2, 4, 1};
    scene.geometry.instances.push_back({0, {}, 1, "unlit"});
    scene.geometry.instances.push_back({0,
        {{-2, 0, 0, 0, 3, 0, 0, 0, 4}, {1e20f, -1e20f, 1e20f}}, 0, "mirrored"});
    const auto lights = emitter::prepare_mesh_lights(scene);
    require(lights.size() == 2 && lights[0].instance_index == 0 && lights[1].instance_index == 2,
        "Shared geometry must produce separate light placements and omit zero emission");
    const std::array original_areas{0.5, 0.5, 0.5};
    const std::array transformed_areas{3.0, 6.0, 4.0};
    static_cast<void>(check_exact_distribution(lights[0], original_areas));
    const auto probabilities = check_exact_distribution(lights[1], transformed_areas);
    for (std::size_t i = 0; i < transformed_areas.size(); ++i)
    {
        near(probabilities[i], transformed_areas[i] / 13.0, 1e-9,
            "Nonuniform scale changes the triangle PMF");
    }
    scene.materials[0].emission = {0, 0, 1e-20f};
    require(emitter::prepare_mesh_lights(scene).size() == 2,
        "Any positive emission component creates a light without a brightness threshold");
    scene.materials[0].emission = {};
    require(emitter::prepare_mesh_lights(scene).empty(), "All emission zero creates no light");
    require(emitter::prepare_mesh_lights(scene::Scene{}).empty(), "Empty scene creates no light");
}

void test_degenerate_emitter()
{
    scene::TriangleMesh mesh;
    triangle(mesh, {}, {1, 0, 0}, {2, 0, 0});
    auto scene = emitting_scene(std::move(mesh));
    invalid([&] { static_cast<void>(emitter::prepare_mesh_lights(scene)); }, "positive surface area");
    scene.materials[0].emission = {};
    require(emitter::prepare_mesh_lights(scene).empty(), "Unlit degenerate geometry is allowed");
}

void test_light_input_validation()
{
    scene::TriangleMesh mesh;
    triangle(mesh, {}, {1, 0, 0}, {0, 1, 0});
    auto scene = emitting_scene(std::move(mesh));
    scene.geometry.instances[0].material_index = 99;
    invalid([&] { static_cast<void>(emitter::prepare_mesh_lights(scene)); }, "material index");
    scene.geometry.instances[0].material_index = 0;
    scene.geometry.instances[0].mesh_index = 99;
    invalid([&] { static_cast<void>(emitter::prepare_mesh_lights(scene)); }, "mesh index");
    scene.geometry.instances[0].mesh_index = 0;
    scene.geometry.meshes[0].triangles[0][0] = 99;
    invalid([&] { static_cast<void>(emitter::prepare_mesh_lights(scene)); }, "vertex index");
    scene.geometry.meshes[0].triangles[0][0] = 0;
    scene.materials[0].emission.x = -1;
    invalid([&] { static_cast<void>(emitter::prepare_mesh_lights(scene)); }, "emission");
}

void test_float_pdf_range()
{
    const auto make = [](float edge)
    {
        scene::TriangleMesh mesh;
        triangle(mesh, {}, {edge, 0, 0}, {0, edge, 0});
        return emitting_scene(std::move(mesh));
    };
    // double では面積を構成できても，GPU の密度を表せない入力は黙って丸めない．
    invalid([&] { static_cast<void>(emitter::prepare_mesh_lights(make(1e-20f))); }, "float range");
    invalid([&] { static_cast<void>(emitter::prepare_mesh_lights(make(1e20f))); }, "float range");
    for (const float edge : {1e-18f, 1e18f})
    {
        const auto light = emitter::prepare_mesh_lights(make(edge)).at(0);
        const std::array areas{0.5 * static_cast<double>(edge) * edge};
        static_cast<void>(check_exact_distribution(light, areas));
    }
}

void test_uniform_index_rejection()
{
    struct Scripted
    {
        std::vector<std::uint32_t> values;
        std::size_t next{};

        std::uint32_t next_uint32()
        {
            return values.at(next++);
        }
    };

    Scripted three{{0, 1, max_coin}};
    require(emitter::uniform_index(three, 3) == 0 && three.next == 2,
        "Reject a product whose low word is below the threshold");
    require(emitter::uniform_index(three, 3) == 2 && three.next == 3,
        "Accepted product uses the high word as column index");

    Scripted ten{{0, 0x80000000u, 0x80000001u, max_coin}};
    require(emitter::uniform_index(ten, 10) == 5 && ten.next == 3,
        "Low word zero is rejected even for nonzero random words");
    require(emitter::uniform_index(ten, 10) == 9 && ten.next == 4,
        "Largest random word maps to the last column");

    Scripted largest{{0, max_coin}};
    require(emitter::uniform_index(largest, max_coin) == max_coin - 1
        && largest.next == 2,
        "Largest supported count must not overflow rejection arithmetic");

    Scripted one{{max_coin}};
    require(emitter::uniform_index(one, 1) == 0 && one.next == 1,
        "One column never rejects");

    Scripted power_of_two{{0, 0x40000000u, 0x80000000u, max_coin}};
    for (std::uint32_t i = 0; i < 4; ++i)
        require(emitter::uniform_index(power_of_two, 4) == i
            && power_of_two.next == i + 1,
            "Power-of-two counts use every random word");
}

void test_emission_sidedness()
{
    emitter::DiffuseEmission emission{{2, 3, 4}, false};
    require(emission.eval({0, 0, 1}, {0, 0, 1}).z == 4, "Front side emits");
    require(cuda_render_math::length(emission.eval({0, 0, 1}, {0, 0, -1})) == 0,
        "Back side of one-sided emitter does not emit");
    require(cuda_render_math::length(emission.eval({0, 0, 1}, {1, 0, 0})) == 0,
        "Tangent direction has no one-sided emission");
    emission.two_sided = true;
    require(emission.eval({0, 0, 1}, {0, 0, -1}).z == 4, "Two-sided emitter emits from its back");
}
} // namespace

int main()
try
{
    test_area_distribution();
    test_small_positive_area();
    test_instance_areas_and_emission();
    test_degenerate_emitter();
    test_light_input_validation();
    test_float_pdf_range();
    test_uniform_index_rejection();
    test_emission_sidedness();
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << "Mesh light sampling test failed: " << error.what() << '\n';
    return 1;
}
