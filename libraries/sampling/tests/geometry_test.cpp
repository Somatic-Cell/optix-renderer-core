#include <renderer/sampling/geometry.hpp>
#include <cuda_render_math/vector_geometry.hpp>

#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace renderer::sampling;
using namespace cuda_render_math;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void check_boundaries()
{
    require(length_squared(sample_uniform_disk_concentric({0.5f, 0.5f})) == 0,
        "同心円写像で正方形の中心が原点に写りません");
    require(length_squared(sample_uniform_disk_concentric({0.5f, 0.0f}) - vec2f{0, -1}) < 1e-12f,
        "同心円写像で負の Y 軸の向きが不正です");
    require(sample_cosine_hemisphere({1.0f - 0x1p-24f, 0.0f}).z > 0,
        "半開区間の上端付近で余弦重み付き PDF が 0 になりました");
    constexpr vec2f u{0.25f, 0.25f};
    require(length_squared(sample_uniform_triangle(u) - vec3f{0.5f, 0.375f, 0.125f}) < 1e-12f,
        "三角形の頂点と重心座標の対応が不正です");
    // z が 1 に丸められるほど狭い円錐でも，半径は 0 ではない．
    const auto narrow = sample_uniform_cone(u, 1.0f - 0x1p-24f);
    require(narrow.x * narrow.x + narrow.y * narrow.y > 0, "狭い円錐が軸上の一点に潰れています");
    require(length_squared(sample_uniform_cone(u, 1)) == 0 && uniform_cone_pdf(1, 1) == 0,
        "開き角 0 の円錐を連続分布として扱っています");

    constexpr double pi = std::numbers::pi;
    require(std::abs(uniform_disk_pdf() * pi - 1) < 1e-6 && uniform_triangle_pdf(4) == 0.25f,
        "面積密度が不正です");
    require(std::abs(uniform_sphere_pdf() * 4 * pi - 1) < 1e-6
        && std::abs(uniform_hemisphere_pdf(0.5f) * 2 * pi - 1) < 1e-6
        && std::abs(cosine_hemisphere_pdf(0.5f) * pi - 0.5) < 1e-6
        && std::abs(uniform_cone_pdf(0.8f, 0.75f) * 0.5 * pi - 1) < 1e-6,
        "立体角密度が不正です");
    require(uniform_hemisphere_pdf(-1) == 0 && cosine_hemisphere_pdf(-1) == 0
        && uniform_cone_pdf(0.5f, 0.75f) == 0, "支持域外の PDF が 0 ではありません");
}

void check_moments()
{
    // 乱数列に依存しない中点格子で分布のモーメントを確認する．
    constexpr int n = 64;
    double polar = 0, concentric = 0, sphere = 0, hemi = 0, cosine = 0, cone = 0, triangle = 0;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
        {
            const vec2f u{(static_cast<float>(i) + 0.5f) / n, (static_cast<float>(j) + 0.5f) / n};
            const auto s = sample_uniform_sphere(u);
            const auto h = sample_uniform_hemisphere(u);
            const auto c = sample_cosine_hemisphere(u);
            const auto k = sample_uniform_cone(u, 0.75f);
            const auto b = sample_uniform_triangle(u);
            for (const auto w : {s, h, c, k})
                require(std::abs(length_squared(w) - 1) < 1e-6f, "方向が単位ベクトルではありません");
            require(h.z >= 0 && c.z > 0 && k.z >= 0.75f, "方向が支持域外です");
            require(b.x >= 0 && b.y >= 0 && b.z >= 0 && std::abs(b.x + b.y + b.z - 1) < 1e-6f,
                "重心座標が三角形の外にあります");
            polar += length_squared(sample_uniform_disk_polar(u));
            concentric += length_squared(sample_uniform_disk_concentric(u));
            sphere += s.z * s.z;
            hemi += h.z;
            cosine += c.z;
            cone += k.z;
            triangle += b.x;
        }
    const auto near = [](double sum, double mean) { return std::abs(sum / (n * n) - mean) < 5e-4; };
    require(near(polar, 0.5) && near(concentric, 0.5), "単位円板の半径の二乗平均が不正です");
    require(near(sphere, 1.0 / 3) && near(hemi, 0.5) && near(cosine, 2.0 / 3)
        && near(cone, 0.875), "方向分布のモーメントが不正です");
    require(near(triangle, 1.0 / 3), "三角形の重心座標の平均が不正です");
}
} // namespace

int main()
try
{
    check_boundaries();
    check_moments();
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}