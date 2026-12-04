#include <renderer/emitter/rectangle.hpp>

#include <array>
#include <iostream>
#include <stdexcept>

int main()
try
{
    using namespace renderer::emitter;
    using cuda_render_math::vec3f;
    RectangleSettings settings{
        .center = {0.0f, 3.0f, 0.0f},
        .half_u = {2.0f, 0.0f, 0.0f},
        .half_v = {0.0f, 0.0f, 0.5f},
        .color = {1.0f, 0.25f, 0.5f},
        .radiance_scale = 4.0f
    };
    const auto light = prepare_rectangle(settings);
    if (light.area != 4.0f || length(light.normal - vec3f{0.0f, -1.0f, 0.0f}) != 0.0f
        || length(sample_position(light, {0.0f, 0.0f}) - vec3f{-2.0f, 3.0f, -0.5f}) != 0.0f
        || length(sample_position(light, {0.75f, 0.5f}) - vec3f{1.0f, 3.0f, 0.0f}) != 0.0f)
        throw std::runtime_error("Rectangle area, orientation, or sampling");

    const std::array<vec3f, 4> expected_corners{{
        {-2.0f, 3.0f, -0.5f}, {2.0f, 3.0f, -0.5f}, {2.0f, 3.0f, 0.5f}, {-2.0f, 3.0f, 0.5f}
    }};
    vec3f double_area{};
    for (unsigned int i = 0; i < 4; ++i)
    {
        const auto p = corner(light, i);
        const auto q = corner(light, (i + 1) % 4);
        if (length(p - expected_corners[i]) != 0.0f)
            throw std::runtime_error("Rectangle boundary must follow the four outer edges");
        double_area = double_area + cross(p - light.center, q - light.center);
    }
    if (length(double_area - light.normal * (2.0f * light.area)) != 0.0f)
        throw std::runtime_error("Boundary winding must agree with emitted side and area");

    if (length(emitted_radiance(light, light.normal) - vec3f{4.0f, 1.0f, 2.0f}) != 0.0f
        || length(emitted_radiance(light, -light.normal)) != 0.0f)
        throw std::runtime_error("One-sided emitted radiance");

    settings.enabled = false;
    const auto disabled = prepare_rectangle(settings);
    if (disabled.area != light.area || length(disabled.radiance) != 0.0f)
        throw std::runtime_error("Disabled emission");

    settings.half_v = {1.0f, 1.0f, 0.0f};
    try
    {
        static_cast<void>(prepare_rectangle(settings));
    }
    catch (const std::invalid_argument&)
    {
        return 0;
    }
    throw std::runtime_error("Non-orthogonal half edges must be rejected");
}
catch (const std::exception& error)
{
    std::cerr << "Rectangle emitter test failed: " << error.what() << '\n';
    return 1;
}
