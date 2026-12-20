#include <renderer/bsdf/ggx_reflection.hpp>
#include <renderer/bsdf/mirror.hpp>
#include <cuda_render_math/vector_geometry.hpp>

#include <cmath>
#include <iostream>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace renderer::bsdf;
using cuda_render_math::vec3f;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void check_visible_normals(const GgxDistribution& ggx, vec3f wo)
{
    // z と方位角の中点格子で VNDF を積分し，サンプルの Y 成分の平均と照合する．
    constexpr int n = 128;
    constexpr double cell = 2 * std::numbers::pi / (n * n);
    double mass = 0, mean = 0, sampled = 0;
    for (int i = 0; i < n; ++i)
    {
        const float z = (static_cast<float>(i) + 0.5f) / n;
        const float radius = std::sqrt(1.0f - z * z);
        for (int j = 0; j < n; ++j)
        {
            const float v = (static_cast<float>(j) + 0.5f) / n;
            const float phi = 2 * std::numbers::pi_v<float> * v;
            const vec3f m{radius * std::cos(phi), radius * std::sin(phi), z};
            const double p = ggx.visible_normal_pdf(wo, m);
            require(p >= 0 && (dot(wo, m) > 0 || p == 0), "不可視の法線に密度があります");
            mass += p * cell;
            mean += m.y * p * cell;
            const auto s = ggx.sample_visible_normal(wo, {v, z});
            require(s.z > 0 && dot(wo, s) > 0 && std::abs(dot(s, s) - 1) < 1e-6f,
                "VNDF サンプルが可視な単位法線ではありません");
            sampled += s.y;
        }
    }
    require(std::abs(mass - 1) < 5e-4 && std::abs(mean - sampled / (n * n)) < 5e-4,
        "VNDF の正規化またはサンプルの一次モーメントが不正です");

    // 球冠の縁で v と標本がほぼ逆向きになる場合も，不可視の法線を返さない．
    const GgxDistribution narrow{{0.04f, 0.13f}};
    const vec3f w{std::sqrt(0.19f), 0, 0.9f};
    const auto edge = narrow.sample_visible_normal(w, {0.5f, 1.0f - 0x1p-24f});
    require(length_squared(edge) == 0 || (edge.z > 0 && dot(w, edge) > 0),
        "球冠の縁で不可視の法線が返されました");
}

void check_reflection(const GgxDistribution& ggx, vec3f wo)
{
    const GgxReflection material{ggx, vec3f{0.04f, 0.5f, 0.9f}};
    const auto mode = TransportMode::radiance;
    const vec3f wi{0.8f, 0, 0.6f};
    const auto m = normalize(wo + wi);
    const float jacobian = 4 * dot(wo, m);
    require(std::abs(material.pdf(wo, wi, mode) * jacobian - ggx.visible_normal_pdf(wo, m)) < 1e-6f
        && std::abs(material.pdf(wi, wo, mode) * jacobian - ggx.visible_normal_pdf(wi, m)) < 1e-6f,
        "順方向または逆方向の反射 PDF が不正です");
    require(length(material.eval(wo, wi, mode) - material.eval(wi, wo, mode)) < 1e-6f,
        "反射の相反性が失われています");
    for (const auto w : {wo, -wo})
    {
        const auto s = material.sample(w, {0, {0.125f, 0.125f}}, mode);
        require(s.measure == DirectionMeasure::solid_angle && s.probability > 0 && w.z * s.wi.z > 0
            && std::abs(s.probability - material.pdf(w, s.wi, mode)) < 1e-5f,
            "反射サンプルの方向または PDF が不正です");
        const auto weight = material.eval(w, s.wi, mode) * (std::abs(s.wi.z) / s.probability);
        require(length(weight - s.weight) < 1e-5f, "反射サンプルの重みが不正です");
    }
    const vec3f z{0, 0, 1};
    require(material.sample(z, {0, {0.99f, 0.99f}}, mode).probability == 0
        && material.pdf(z, -z, mode) == 0, "反対半球への反射を受理または再抽選しています");
}

void check_roughness_and_mirror()
{
    constexpr auto mode = TransportMode::radiance;
    const vec3f z{0, 0, 1};
    constexpr GgxDistribution narrow{{0, 0.5f}};
    static_assert(narrow.alpha().x == 1e-4f && narrow.alpha().y == 0.5f);
    constexpr auto smooth = GgxDistribution::from_roughness({0.005f, 0});
    static_assert(smooth.alpha().x == 1e-4f && smooth.alpha().y == 1e-4f);
    const GgxReflection glossy{smooth, vec3f{0.5f}};
    const auto s = glossy.sample(z, {}, mode);
    require(s.measure == DirectionMeasure::solid_angle && s.probability > 0
        && std::isfinite(s.probability) && glossy.pdf(z, z, mode) == s.probability
        && glossy.eval(z, z, mode).x > 0, "粗さの下限で GGX が連続分布になっていません");

    const Mirror mirror{vec3f{0.2f, 0.5f, 0.8f}};
    const vec3f wo{0.48f, 0.64f, 0.6f};
    for (const auto w : {wo, -wo})
    {
        const auto r = mirror.sample(w, {}, mode);
        require(r.measure == DirectionMeasure::discrete && r.probability == 1
            && r.wi.x == -w.x && r.wi.y == -w.y && r.wi.z == w.z
            && length_squared(r.weight - mirror.reflectance) == 0
            && mirror.pdf(w, r.wi, mode) == 0 && length_squared(mirror.eval(w, r.wi, mode)) == 0,
            "完全鏡面反射の方向，重みまたは確率測度が不正です");
    }
}
} // namespace

int main()
try
{
    const auto alpha = GgxDistribution::from_roughness({0.25f, 0.5f}).alpha();
    require(alpha.x == 0.0625f && alpha.y == 0.25f, "粗さから分布のパラメータへの変換が不正です");
    const GgxDistribution ggx{{0.4f, 0.75f}};
    const vec3f wo{0, 0.8f, 0.6f};
    const vec3f wi{0.8f, 0, 0.6f};
    const float slope = 0.4f * wi.x / wi.z;
    const float sx = std::sqrt(1 + slope * slope);
    const float sy = std::sqrt(2.0f);
    require(std::abs(ggx.d(wi) * (0.3f * std::numbers::pi_v<float> * 4.36f * 4.36f) - 1) < 1e-6f
        && std::abs(ggx.smith_g1(wo) - 2 / (1 + sy)) < 1e-6f
        && std::abs(ggx.smith_g2(wo, wi) - 2 / (sx + sy)) < 1e-6f,
        "異方性 GGX または高さ相関を含む Smith 項が不正です");
    require(std::abs(fresnel_schlick(0.5f, 0.04f) - 0.07f) < 1e-6f
        && std::abs(fresnel_dielectric(1, 1.5f) - 0.04f) < 1e-6f
        && fresnel_dielectric(-0.5f, 1.5f) == 1, "Fresnel 反射率または全反射の判定が不正です");
    check_visible_normals(ggx, wo);
    check_reflection(ggx, wo);
    check_roughness_and_mirror();
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}