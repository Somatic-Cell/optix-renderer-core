#pragma once

#include <cuda_render_math/vector_geometry.hpp>
#include <cuda_render_math/vector_math.hpp>
#include <optix.h>
#include <cfloat>

namespace renderer::optix_scene::device
{
using cuda_render_math::vec3f;

struct TriangleHit
{
    vec3f position;
    vec3f normal;
    float normal_offset;
};

__device__ inline float transform_coordinate(const float* row, vec3f point)
{
    // 平行移動を最後に足す．原点から遠いインスタンスでも平行移動の丸めは 1 回で済む．
    return __fadd_rn(row[3], __fmaf_rn(row[0], point.x, __fmaf_rn(row[1], point.y, row[2] * point.z)));
}

// 各行で |M| * (|p|, 1) を計算する．係数の符号による桁落ちは誤差の上限に含めない．
__device__ inline vec3f absolute_transform(const float* matrix, vec3f point)
{
    const auto p = cuda_render_math::abs(point);
    const auto row_bound = [p](const float* row) {
        return fabsf(row[0]) * p.x + fabsf(row[1]) * p.y + fabsf(row[2]) * p.z + fabsf(row[3]);
    };
    return {row_bound(matrix), row_bound(matrix + 4), row_bound(matrix + 8)};
}

__device__ inline TriangleHit triangle_hit(vec3f p0, vec3f p1, vec3f p2, vec3f object_normal, bool compute_offset)
{
    using namespace cuda_render_math;
    const auto e1 = p1 - p0;
    const auto e2 = p2 - p0;
    const auto uv = optixGetTriangleBarycentrics();
    const auto interpolate = [uv](float a, float b, float base) {
        return __fadd_rn(base, __fmaf_rn(uv.x, a, uv.y * b));
    };
    const vec3f object_position{interpolate(e1.x, e2.x, p0.x), interpolate(e1.y, e2.y, p0.y),
        interpolate(e1.z, e2.z, p0.z)};

    float forward[12], inverse[12];
    optixGetObjectToWorldTransformMatrix(forward);
    optixGetWorldToObjectTransformMatrix(inverse);
    const vec3f position{transform_coordinate(forward, object_position),
        transform_coordinate(forward + 4, object_position), transform_coordinate(forward + 8, object_position)};
    const auto normal_column = [&](int i) {
        return dot(vec3f{inverse[i], inverse[i + 4], inverse[i + 8]}, object_normal);
    };
    const vec3f unnormalized{normal_column(0), normal_column(1), normal_column(2)};
    const float normal_length = length(unnormalized);
    const vec3f normal = unnormalized / normal_length;
    if (!compute_offset) return {position, normal, 0.0f};

    // van Antwerpen (NVIDIA, 2023): 三角形の再構成，RTX の交差判定，往復の座標変換の
    // 誤差を法線に射影する．変換・交差の係数は上側に丸めて共通に 2 * FLT_EPSILON とした．
    // https://developer.nvidia.com/blog/solving-self-intersection-artifacts-in-directx-raytracing/
    constexpr float bound = 2.0f * FLT_EPSILON;
    const float extent = 2.0f * fmaxf(max_abs_component(e1), max_abs_component(e2));
    const auto object_error = abs(p0) * (0.5f * FLT_EPSILON)
        + (vec3f{extent} + absolute_transform(inverse, position)) * bound;
    const auto world_error = absolute_transform(forward, object_position) * bound;
    const float offset = dot(abs(normal), world_error) + dot(abs(object_normal), object_error) / normal_length;
    return {position, normal, offset};
}

__device__ inline vec3f shadow_origin(vec3f p, vec3f toward, float offset)
{
    // 成分ごとに表面から離れる向きに丸め，原点を不確かさの区間の外側に置く．
    const auto moved = [offset](float x, float n) {
        return n < 0.0f ? __fmaf_rd(offset, n, x) : __fmaf_ru(offset, n, x);
    };
    return {moved(p.x, toward.x), moved(p.y, toward.y), moved(p.z, toward.z)};
}
} // namespace renderer::optix_scene::device
