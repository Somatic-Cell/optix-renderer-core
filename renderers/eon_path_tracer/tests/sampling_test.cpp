#include "../shared/sampling.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace renderer;
using namespace renderer::eon_path_tracer;
using namespace cuda_render_math;

// 同じ単位放射輝度の矩形を面積求積，BSDF 標本のみ，両者の MIS で積分する．
// カメラも OptiX も必要としない．特に最後の BSDF 側の相補重みを確認する．
void check(Sampler method)
{
    const Proposal q{method, {vec3f{1.0f}, 1.0f}, {std::sqrt(0.96f), 0.0f, 0.2f}};
    const auto light = emitter::prepare_rectangle({
        .center = {0, 0, 1}, .half_u = {1, 0, 0}, .half_v = {0, -1, 0}});
    double exact = 0, pt = 0, mis = 0;
    constexpr int n = 256;
    for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
    {
        const vec2f u{(i + 0.5f) / n, (j + 0.5f) / n};
        const auto x = emitter::sample_position(light, u);
        const auto wi = normalize(x);
        const float d2 = dot(x, x);
        const float p = light_pdf(light, wi, d2);
        const float f = q.eon.eval(q.wo, wi, bsdf::TransportMode::radiance).x;
        exact += 4.0 * f / (d2 * d2);
        mis += f * wi.z / p * mis_weight(p, q.pdf(wi));

        const auto s = q.sample(u);
        const float pdf = q.pdf(s.wi);
        if (!(pdf > 0.0f && std::abs(s.probability - pdf) < 1.0e-5f))
            throw std::runtime_error("sample/pdf mismatch");
        const float t = light_distance(light, {}, s.wi);
        if (t > 0.0f)
        {
            pt += s.weight.x;
            mis += s.weight.x * mis_weight(pdf, light_pdf(light, s.wi, t * t));
        }
    }
    if (!(std::abs(pt / exact - 1) < 0.01 && std::abs(mis / exact - 1) < 0.001))
        throw std::runtime_error("Rectangle integral mismatch");
}

int main()
try
{
    check(Sampler::cosine);
    check(Sampler::cltc_uniform);
    return 0;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
