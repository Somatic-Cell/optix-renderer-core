#include <renderer/polygonal_lighting/kt_lut.hpp>

#include <stdexcept>

#if defined(RENDERER_ENABLE_KT2025)
#include <cuda_render_math/matrix_numerics.hpp>

#include <algorithm>
#include <cmath>
#endif

namespace renderer::polygonal_lighting::detail
{
#if defined(RENDERER_ENABLE_KT2025)
namespace
{
// KT, Shah & Narayanan (2025), VolumeLTC, OptixRenderer/precomputation/hg_ltu.cuh
#include "kt2025_hg_ltu.inc"
static_assert(LTU_HG_WIDTH == 128 && LTU_HG_HEIGHT == 1);

struct Table
{
    const float* rows[3];
};

constexpr Table negative{{ltu_hg_1, ltu_hg_2, ltu_hg_3}};
constexpr Table positive{{ltl_hg_1, ltl_hg_2, ltl_hg_3}};

KtLobe lookup(const Table& table, float u, bool lower)
{
    // 公開実装の正規化座標と clamp．CUDA の線形補間に合わせて小数部を 1/256 刻みに丸める．
    const float x = std::clamp(u * LTU_HG_WIDTH - 0.5f, 0.0f, LTU_HG_WIDTH - 1.0f);
    const int i = static_cast<int>(x);
    const int j = (std::min)(i + 1, LTU_HG_WIDTH - 1);
    const float t = std::nearbyint((x - static_cast<float>(i)) * 256.0f) / 256.0f;
    const auto read = [&](int row, int channel)
    {
        const auto* data = table.rows[row] + channel;
        return (1.0f - t) * data[4 * i] + t * data[4 * j];
    };

    // 表は順変換を保持する．下半球では第 3 行だけを反転し，振幅はそのまま使う．
    cuda_render_math::mat3f matrix;
    for (int row = 0; row < 3; ++row)
        for (int col = 0; col < 3; ++col)
            matrix(row, col) = lower && row == 2 ? -read(row, col) : read(row, col);

    cuda_render_math::mat3f inverse;
    if (!cuda_render_math::try_inverse(matrix, inverse))
        throw std::runtime_error("Cannot invert the interpolated KT 2025 matrix");
    return {{inverse.row(0), inverse.row(1), inverse.row(2)}, read(2, 3)};
}
} // namespace

bool kt_lut_available() noexcept { return true; }

KtFit prepare_kt_fit(float g)
{
    if (!(g >= -0.99f && g <= 0.99f))
        throw std::invalid_argument("KT 2025 requires finite g in [-0.99, 0.99]");
    // hg_ltu_utils.cuh の fetchHGLtuMatrix と同じく，g = 0 も前者の分岐を使う．
    if (g <= 0.0f)
        return {lookup(negative, 1.0f + g, false), lookup(positive, -g, true)};
    return {lookup(positive, g, false), lookup(negative, 1.0f - g, true)};
}
#else
bool kt_lut_available() noexcept { return false; }

KtFit prepare_kt_fit(float)
{
    throw std::runtime_error("KT 2025 LUT unavailable. Configure with -DRENDERER_ENABLE_KT2025=ON and rebuild.");
}
#endif
} // namespace renderer::polygonal_lighting::detail