#pragma once

#include <renderer/bsdf/lambert.hpp>
#include <renderer/camera/settings.hpp>
#include <renderer/emitter/rectangle.hpp>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace renderer::direct_lighting
{
[[nodiscard]] inline camera::Settings default_camera()
{
    camera::Settings camera;
    camera.pose.position = {0.0f, 2.0f, 5.0f};
    return camera;
}

struct Settings
{
    std::uint64_t seed = 1;
    // 画素中心からの一次レイは 1 本．各交点で光源 1 枚につきこの個数をサンプルする．
    std::uint32_t light_samples = 16;
    bool visibility = true;
    cuda_render_math::vec3f reflectance{0.7f};
    std::vector<emitter::RectangleSettings> lights{
        {{-1.25f, 2.0f, 0.10f}, {0.50f, 0.15f, 0}, {0, 0, 0.45f}, {1, 0.55f, 0.30f}, 8},
        {{ 1.25f, 1.7f,-0.50f}, {0.45f,-0.18f, 0}, {0, 0, 0.40f}, {0.30f, 0.55f, 1}, 7}
    };
};

inline void validate_sampling_and_material(const Settings& settings)
{
    if (settings.light_samples == 0)
        throw std::invalid_argument("light_samples must be positive");
    bsdf::validate_reflectance(settings.reflectance);
}

inline void validate_settings(const Settings& settings)
{
    validate_sampling_and_material(settings);
    for (std::size_t i = 0; i < settings.lights.size(); ++i)
    {
        try { static_cast<void>(emitter::prepare_rectangle(settings.lights[i])); }
        catch (const std::invalid_argument& error)
        {
            throw std::invalid_argument("lights[" + std::to_string(i) + "]: " + error.what());
        }
    }
}
} // namespace renderer::direct_lighting
