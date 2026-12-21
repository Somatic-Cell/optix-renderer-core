#pragma once

#include <cuda_render_math/vector.hpp>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace renderer::polygonal_lighting
{
enum class Quadrature : std::uint32_t { trapezoid, left };

// ワールド座標の単位長さ当たりの消散係数と単一散乱アルベド．
// miss_distance は一次レイが物体にも光源にも当たらない場合にのみ使う．
struct MediumSettings
{
    cuda_render_math::vec3f sigma_t{};
    cuda_render_math::vec3f albedo{1.0f};
    float g{};
    float miss_distance{};
    std::uint32_t quadrature_intervals = 16;
    Quadrature quadrature = Quadrature::trapezoid;
    bool volume_only = false;
};
} // namespace renderer::polygonal_lighting
