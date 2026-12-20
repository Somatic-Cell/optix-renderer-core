#include <renderer/bsdf/metallic_roughness.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
using namespace renderer::bsdf;

constexpr vec3f color{0.8f, 0.25f, 0.06f};
constexpr vec2f roughness{0.45f, 0.8f};
constexpr auto ggx = GgxDistribution::from_roughness(roughness);
constexpr auto mode = TransportMode::radiance;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void check_mixture()
{
    const vec3f wo{0.96f, 0, 0.28f};
    const vec3f wi{-0.8f, 0, 0.6f};
    const auto cos_m = dot(wo, normalize(wo + wi));

    // glTF の金属と誘電体を個別に評価し，混合後の式と照合する．
    const Lambert lambert{color};
    const GgxReflection metal{ggx, color};
    const GgxReflection coating{ggx, vec3f{0.04f}};
    const auto dielectric = coating.eval(wo, wi, mode)
        + lambert.eval(wo, wi, mode) * (1 - fresnel_schlick(cos_m, 0.04f));
    for (const float t : {0.0f, 0.35f, 1.0f})
    {
        const MetallicRoughness material{color, t, roughness};
        const auto expected = (1 - t) * dielectric + t * metal.eval(wo, wi, mode);
        require(length(material.eval(wo, wi, mode) - expected) < 2e-6f
            && length(material.eval(wi, wo, TransportMode::importance) - expected) < 2e-6f,
            "金属と誘電体の混合または相反性が不正です");
    }

    constexpr float t = 0.35f;
    const MetallicRoughness material{color, t, roughness};
    for (const auto w : {wo, wi, -wo, -wi})
    {
        const float mean = (color.x + color.y + color.z) / 3;
        const float specular = fresnel_schlick(w.z, (1 - t) * 0.04f + t * mean);
        const float p = specular / (specular + (1 - t) * 0.96f * mean);
        // 選択境界の両側で，方向は選んだローブ，PDF と重みは材質全体に一致する．
        for (float offset : {-0.001f, 0.001f})
        {
            const BsdfSampleInput u{p + offset, {0.125f, 0.125f}};
            const auto s = material.sample(w, u, mode);
            const auto proposal = offset < 0 ? metal.sample(w, u, mode) : lambert.sample(w, u, mode);
            require(s.probability > 0 && s.measure == DirectionMeasure::solid_angle
                && s.event == ScatteringEvent::reflection && length(s.wi - proposal.wi) < 1e-6f,
                "選択したローブと反射方向が一致しません");
            const float pdf = p * metal.pdf(w, s.wi, mode) + (1 - p) * lambert.pdf(w, s.wi, mode);
            const auto weight = material.eval(w, s.wi, mode) * (std::abs(s.wi.z) / pdf);
            require(std::abs(s.probability - pdf) < 1e-5f * pdf
                && std::abs(material.pdf(w, s.wi, mode) - pdf) < 1e-5f * pdf
                && length(s.weight - weight) < 1e-5f, "混合 PDF または重みが不正です");
        }
    }
}

void check_boundaries()
{
    const vec3f z{0, 0, 1};
    const MetallicRoughness rough{color, 0, {1, 1}};
    require(rough.sample(z, {0, {0, 0.9f}}, mode).probability == 0
        && rough.pdf(z, -z, mode) == 0 && length_squared(rough.eval(z, -z, mode)) == 0,
        "反対半球への標本が再抽選されたか，透過が発生しています");

    // 純金属は基底色が黒でも GGX のみを選ぶ．粗さ 0 はデルタ分布に切り替えない．
    const BsdfSampleInput u{0.999f, {0.1f, 0.2f}};
    for (const auto c : {color, vec3f{}})
    {
        const MetallicRoughness pure{c, 1, {0, 0}};
        const GgxReflection reference{GgxDistribution{{0, 0}}, c};
        const auto s = pure.sample(z, u, mode);
        const auto g = reference.sample(z, u, mode);
        require(s.measure == DirectionMeasure::solid_angle && s.probability > 0
            && std::abs(s.probability - g.probability) < 1e-5f * g.probability
            && length(s.wi - g.wi) < 1e-6f && length(s.weight - g.weight) < 1e-5f,
            "純金属がクランプ後の GGX と一致しません");
    }
}
} // namespace

int main()
try
{
    check_mixture();
    check_boundaries();
}
catch (const std::exception& error)
{
    std::cerr << error.what() << '\n';
    return 1;
}
