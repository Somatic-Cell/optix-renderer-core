#include "../shared/sampling.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace renderer;
using namespace renderer::eon_path_tracer;
using namespace cuda_render_math;

namespace
{
// 同じ矩形を面積求積，BSDF 標本のみ，両者の MIS で積分する．
// 白色環境の単一反射も同じ標本で調べる．
template<class Proposal>
void check(const char* name)
{
    const Surface surface{{vec3f{1.0f}, 1.0f}, {std::sqrt(0.96f), 0.0f, 0.2f}};
    const Proposal q{surface};
    const auto light = emitter::prepare_rectangle({
        .center = {0, 0, 1}, .half_u = {1, 0, 0}, .half_v = {0, -1, 0}});
    double exact = 0, pt = 0, mis = 0, furnace = 0;
    constexpr int n = 256;
    for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
    {
        const vec2f u{(i + 0.5f) / n, (j + 0.5f) / n};
        const auto x = emitter::sample_position(light, u);
        const auto wi = normalize(x);
        const float d2 = dot(x, x);
        const float p = light_pdf(light, wi, d2);
        const float f = surface.eon.eval(surface.wo, wi, bsdf::TransportMode::radiance).x;
        exact += 4.0 * f / (d2 * d2);
        mis += f * wi.z / p * mis_weight(p, q.pdf(wi));

        const auto s = q.sample(u);
        const float pdf = q.pdf(s.wi);
        if (!(pdf > 0.0f && std::abs(s.probability - pdf) < 1.0e-5f))
            throw std::runtime_error("sample/pdf mismatch");
        furnace += s.weight.x;
        const float t = light_distance(light, {}, s.wi);
        if (t > 0.0f)
        {
            pt += s.weight.x;
            mis += s.weight.x * mis_weight(s.probability, light_pdf(light, s.wi, t * t));
        }
    }
    std::cout << name << "  white=" << furnace / (n*n) << "  PT/reference=" << pt / exact
              << "  MIS/reference=" << mis / exact << '\n';
    if (!(std::abs(furnace / (n*n) - 1) < 0.001))
        throw std::runtime_error("White furnace mismatch");
    if (!(std::abs(pt / exact - 1) < 0.01 && std::abs(mis / exact - 1) < 0.001))
        throw std::runtime_error("Rectangle integral mismatch");
}

void check_atc5()
{
    const vec3f wo{std::sqrt(0.96f), 0.0f, 0.2f};
    const Atc5Proposal q{{{vec3f{1.0f}, 1.0f}, wo}};
    const auto s = q.sample({0.25f, 0.375f});
    const vec3f expected{0.002346058f, 0.406556278f, 0.913622797f};
    if (!(length(s.wi - expected) < 5e-6f && std::abs(s.probability - 0.249820903f) < 5e-6f
        && std::abs(q.pdf(s.wi) - 0.249820933f) < 5e-6f && q.pdf({1, 0, 0}) == 0.0f
        && q.pdf({0, 0, -1}) == 0.0f))
        throw std::runtime_error("ATC-5 reference mismatch");

    // 白色で学習した係数は反射率に依存しない．重みには実際の色を使う．
    const vec3f color{0.2f, 0.6f, 0.8f};
    const Atc5Proposal lambert{{{color, 0.0f}, wo}};
    const auto l = lambert.sample({0.375f, 0.25f});
    if (!(length(l.weight - color) < 5e-6f
        && std::abs(l.probability - sampling::cosine_hemisphere_pdf(l.wi.z)) < 5e-6f))
        throw std::runtime_error("ATC-5 Lambert limit mismatch");
}
} // namespace

int main()
try
{
    check_atc5();
    check<CosineProposal>("cosine");
    check<CltcUniformProposal>("cltc_uniform");
    check<Atc5Proposal>("atc5_t0_safe");
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
