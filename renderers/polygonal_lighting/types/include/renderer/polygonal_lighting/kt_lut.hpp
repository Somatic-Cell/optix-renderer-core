#pragma once

#include <cuda_render_math/vector.hpp>

namespace renderer::polygonal_lighting::detail
{
// 均質媒質の g は全画素で共通．ホストで補間・反転した後の行列と振幅だけを渡す．
struct KtLobe
{
    cuda_render_math::vec3f rows[3]{}; // M の逆行列，行優先
    float amplitude{};
};

struct KtFit
{
    KtLobe upper{}, lower{};
};

[[nodiscard]] bool kt_lut_available() noexcept;
[[nodiscard]] KtFit prepare_kt_fit(float g);
} // namespace renderer::polygonal_lighting::detail
