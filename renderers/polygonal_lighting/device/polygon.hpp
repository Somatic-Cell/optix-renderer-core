#pragma once

#include <renderer/polygonal_lighting/polygon_lights.hpp>
#include <renderer/sampling/geometry.hpp>

namespace renderer::polygonal_lighting::detail
{
using cuda_render_math::vec2f;
using cuda_render_math::vec3f;

struct AreaSample
{
    vec3f point;
    float inverse_pdf;
};

// いずれも 2 次元の標本を使用する．矩形では三角形選択も平方根も不要
[[nodiscard]] CUDA_RENDER_MATH_HD inline AreaSample sample_polygon(
    const PolygonLight& light, const PolygonVertex* vertices, vec2f u)
{
    const auto p0 = vertices[0].position;
    if (light.rectangle)
    {
        const auto e1 = vertices[1].position - p0;
        const auto e2 = vertices[3].position - p0;
        return {p0 + (e1 * u.x + e2 * u.y), light.area};
    }

    unsigned int i = 2;
    float inverse_pdf = light.area;
    if (light.count > 3)
    {
        while (i + 1 < light.count && u.x >= vertices[i].cdf) ++i;
        const float lo = vertices[i - 1].cdf;
        u.x = (u.x - lo) / (vertices[i].cdf - lo);
        inverse_pdf = vertices[i].inverse_pdf;
    }
    const auto b = sampling::sample_uniform_triangle(u);
    const auto e1 = vertices[i - 1].position - p0;
    const auto e2 = vertices[i].position - p0;
    return {p0 + (e1 * b.y + e2 * b.z), inverse_pdf};
}

// カメラに最も近い発光面までに一次レイを制限する．片面光源の裏側も不透明．
// 物体上での照明積分にはこの交差判定を使わない．
[[nodiscard]] CUDA_RENDER_MATH_HD inline vec3f camera_emission(
    const PolygonLights& polygons, vec3f origin, vec3f direction, float& t_max)
{
    vec3f result{};
    for (unsigned int i = 0; i < polygons.count; ++i)
    {
        const auto& light = polygons.lights[i];
        const auto* v = polygons.vertices + light.first;
        const float denom = dot(light.normal, direction);
        if (denom == 0.0f) continue;
        const float t = dot(light.normal, v[0].position - origin) / denom;
        if (!(t > 0.0f && t < t_max)) continue;
        const auto p = origin + direction * t;
        auto a = v[light.count - 1].position;
        bool inside = true;
        for (unsigned int j = 0; j < light.count; ++j)
        {
            const auto b = v[j].position;
            if (dot(cross(b - a, p - a), light.normal) < 0.0f)
            {
                inside = false;
                break;
            }
            a = b;
        }
        if (inside)
        {
            t_max = t;
            result = light.emission.eval(-denom);
        }
    }
    return result;
}
} // namespace renderer::polygonal_lighting::detail