#include <renderer/interaction/normal_mapping.hpp>

#include <iostream>
#include <stdexcept>

namespace
{
using namespace cuda_render_math;
using namespace renderer::interaction;

void check(vec3f value, vec3f expected, const char* message)
{
    if (!(length_squared(value - expected) < 1e-10f)) throw std::runtime_error(message);
}

void check_normal_mapping()
{
    // (0.6, 0, 0.8) の X と Y にだけ強度を適用する．BC5 の Z は強度に依存しない．
    const auto rgb = decode_normal_rgb({0.8f, 0.5f, 0.9f}, 0.5f);
    check(rgb, {0.3f, 0, 0.8f}, "RGB 法線の復号が不正です");
    check(decode_normal_xy({0.6f, 0}, 0.5f), rgb, "BC5 法線の強度が不正です");
    check(decode_normal_xy({1, -1}, 1), {1, -1, 0}, "BC5 の量子化誤差で Z が非有限です");

    const vec3f ng{0, 0, 1};
    const vec3f local = normalize(vec3f{1, 2, 3});
    // 変換後の接線は長さが 1 とは限らず，補間法線に平行な成分を含み得る．
    check(mapped_shading_normal(ng, ng, {-2, 0, 1}, -1, local),
        {-local.x, local.y, local.z}, "鏡映時の接空間が不正です");
    check(mapped_shading_normal(ng, ng, {-2, 0, 1}, 1, local),
        {-local.x, -local.y, local.z}, "従法線の反転が不正です");

    const vec3f ns{0.8f, 0, 0.6f};
    const vec3f t{0.6f, 0, -0.8f};
    check(mapped_shading_normal(ng, ns, t, 1, {0, 0, 1}), ns, "平坦なマップで元の法線が変化しました");
    check(mapped_shading_normal(ng, ns, ns, 1, local), ns, "退化した接線を使用しています");
    check(mapped_shading_normal(ng, ns, t, 1, {1, 0, 0.1f}), ns, "幾何法線の裏側を向いています");
}
} // namespace

int main()
{
    try { check_normal_mapping(); }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}