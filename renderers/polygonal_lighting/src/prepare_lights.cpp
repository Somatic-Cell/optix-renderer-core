#include <renderer/polygonal_lighting/prepare_lights.hpp>
#include <renderer/emitter/rectangle.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace renderer::polygonal_lighting
{
namespace
{
using namespace cuda_render_math;

float positive_float(double value)
{
    if (!(value >= (std::numeric_limits<float>::min)() && value <= (std::numeric_limits<float>::max)()))
        throw std::invalid_argument("area or inverse PDF outside the positive float range");
    return static_cast<float>(value);
}

// 外周の向きと面積を double で求める．原点からの距離に依存しないように頂点 0 を引く．
void prepare_boundary(PolygonLight& light, PolygonVertex* vertices)
{
    const auto n = light.count;
    const auto point = [&](unsigned int i) { return vector_cast<double>(vertices[i].position); };
    const auto origin = point(0);
    vec3d area_vector{};
    double radius = 0.0;
    for (unsigned int i = 1; i < n; ++i)
    {
        const auto v = point(i) - origin;
        radius = (std::max)(radius, length(v));
        if (i > 1) area_vector += cross(point(i - 1) - origin, v);
    }
    const double twice_area = length(area_vector);
    if (!(twice_area > 0.0)) throw std::invalid_argument("degenerate boundary");
    const auto normal = area_vector / twice_area;
    const double tolerance = 32.0 * std::numeric_limits<float>::epsilon() * radius;
    for (unsigned int i = 0; i < n; ++i)
    {
        const auto a = point(i);
        if (std::abs(dot(normal, a - origin)) > tolerance)
            throw std::invalid_argument("vertices must be coplanar");
        const auto next = (i + 1) % n;
        const auto inward = cross(normal, point(next) - a);
        // 隣り合う辺の向きだけでは星形を検出できない．各辺について全頂点を調べる．
        for (unsigned int j = 0; j < n; ++j)
            if (j != i && j != next && !(dot(inward, point(j) - a) > 0.0))
                throw std::invalid_argument("expected a strictly convex boundary in cyclic order");
    }
    light.normal = vector_cast<float>(normal);
    light.area = positive_float(0.5 * twice_area);
    if (light.rectangle || n == 3) return;

    // 面積比例で三角形を選び，残りの乱数を再利用する．float に量子化した区間の
    // 実際の幅で面積を割り，選択確率の丸めが積分値に直接入らないようにする．
    double prefix = 0.0;
    for (unsigned int i = 2; i < n; ++i)
    {
        const auto a = point(i - 1) - origin;
        const auto b = point(i) - origin;
        const double area = dot(normal, cross(a, b));
        prefix += area;
        const float cdf = i + 1 == n ? 1.0f : static_cast<float>(prefix / twice_area);
        const double probability = static_cast<double>(cdf) - vertices[i - 1].cdf;
        if (!(probability > 0.0)) throw std::invalid_argument("unrepresentable triangle probability");
        vertices[i].cdf = cdf;
        vertices[i].inverse_pdf = positive_float(0.5 * area / probability);
    }
}

void prepare_one(const LightSettings& input, PolygonLight& light, PolygonVertex* vertices,
    unsigned int remaining)
{
    const auto le = input.radiance;
    if (!is_all_finite(le) || le.x < 0 || le.y < 0 || le.z < 0)
        throw std::invalid_argument("radiance must be finite and nonnegative");
    light.emission = {le, input.two_sided};
    const bool rectangle = input.type == LightShape::rectangle;
    const auto count = rectangle ? 4u : input.vertices.size();
    if (count > remaining)
        throw std::invalid_argument("the combined light boundary exceeds 64 vertices");
    light.count = static_cast<unsigned int>(count);
    light.rectangle = rectangle;
    if (rectangle)
    {
        if (!input.vertices.empty()) throw std::invalid_argument("rectangle cannot have vertices");
        const auto rect = emitter::prepare_rectangle({input.center, input.half_u, input.half_v, le});
        for (unsigned int i = 0; i < 4; ++i)
            vertices[i].position = emitter::corner(rect, i);
    }
    else
    {
        if (input.type != LightShape::triangle && input.type != LightShape::polygon)
            throw std::invalid_argument("unknown light shape");
        if (count < 3 || (input.type == LightShape::triangle && count != 3))
            throw std::invalid_argument("triangle needs 3 vertices, polygon needs at least 3");
        for (unsigned int i = 0; i < count; ++i)
            vertices[i].position = input.vertices[i];
    }
    for (unsigned int i = 0; i < count; ++i)
        if (!is_all_finite(vertices[i].position)) throw std::invalid_argument("nonfinite vertex");
    prepare_boundary(light, vertices);
}
} // namespace

PolygonLights prepare_lights(std::span<const LightSettings> settings)
{
    if (settings.size() > PolygonLights::max_lights)
        throw std::invalid_argument("expected at most 8 polygonal lights");
    PolygonLights result{};
    unsigned int cursor = 0;
    for (const auto& input : settings)
    {
        if (input.id.empty() || input.id.find('\0') != std::string::npos)
            throw std::invalid_argument("light id must be nonempty and contain no NUL");
        for (unsigned int i = 0; i < result.count; ++i)
            if (settings[i].id == input.id) throw std::invalid_argument("duplicate light id '" + input.id + "'");
        auto& light = result.lights[result.count];
        light.first = cursor;
        try
        {
            prepare_one(input, light, result.vertices + cursor, PolygonLights::max_vertices - cursor);
        }
        catch (const std::invalid_argument& error)
        {
            throw std::invalid_argument("Light '" + input.id + "': " + error.what());
        }
        cursor += light.count;
        ++result.count;
    }
    return result;
}
} // namespace renderer::polygonal_lighting
