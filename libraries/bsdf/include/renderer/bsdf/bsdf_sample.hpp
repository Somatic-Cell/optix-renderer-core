#pragma once

#include <cuda_render_math/vector.hpp>

namespace renderer::bsdf
{
enum class TransportMode { radiance, importance };
enum class ScatteringEvent { reflection, transmission };
enum class DirectionMeasure { solid_angle, discrete };

struct BsdfSampleInput
{
    float component;                       // ローブを選ぶ [0, 1) の値
    cuda_render_math::vec2f direction;     // 方向を選ぶ [0, 1)² の値
};

struct BsdfSample
{
    cuda_render_math::vec3f wi;            // 散乱点から外へ向かう局所単位方向
    cuda_render_math::vec3f weight;        // スループットに掛ける値．連続成分では f |wi.z| / p
    // solid_angle なら立体角密度，discrete なら選択確率．ローブ選択を含み，0 は無効サンプルを示す．
    float probability{};
    DirectionMeasure measure = DirectionMeasure::solid_angle;
    ScatteringEvent event = ScatteringEvent::reflection;
};
} // namespace renderer::bsdf
