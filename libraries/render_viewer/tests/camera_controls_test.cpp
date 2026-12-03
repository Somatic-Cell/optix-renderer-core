#include "../src/camera_panel.hpp"

#include <cuda_render_math/vector_geometry.hpp>

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace
{
namespace camera = renderer::camera;
namespace math = cuda_render_math;
using renderer::render_viewer::CameraPanel;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void near(float actual, float expected, const char* message)
{
    require(std::isfinite(actual) && std::abs(actual - expected) < 2.0e-5f, message);
}

void near(math::vec3f actual, math::vec3f expected, const char* message)
{
    near(actual.x, expected.x, message);
    near(actual.y, expected.y, message);
    near(actual.z, expected.z, message);
}

void check_orbit_and_pan()
{
    camera::Settings settings;
    settings.projection = camera::Orthographic{2.0f};
    CameraPanel panel(settings, {800, 600});
    require(panel.navigate({.orbit_x = 0.5f}), "Orbit was rejected");
    near(panel.settings().pose.position, {-2.0f, 0.0f, 0.0f}, "Quarter-turn orbit");
    near(panel.settings().pose.target, settings.pose.target, "Orbit moved target");
    near(math::length(panel.settings().pose.position), 2.0f, "Orbit changed distance");

    panel.reset();
    require(panel.navigate({.pan_x = 0.25f, .pan_y = 0.125f}), "Pan was rejected");
    near(panel.settings().pose.position, {-0.5f, 0.25f, 2.0f}, "Pan position");
    near(panel.settings().pose.target, {-0.5f, 0.25f, 0.0f}, "Pan target");
    near(panel.prepared().forward, {0.0f, 0.0f, -1.0f}, "Pan changed orientation");

    panel.reset();
    require(panel.navigate({.orbit_y = 2.0f}), "Pole-limited orbit was rejected");
    require(panel.settings().pose.position.y > 1.99f, "Orbit did not approach the pole");
    require(math::is_all_finite(panel.prepared().right), "Pole produced invalid basis");
}

void check_projection_and_reset()
{
    camera::Settings initial;
    initial.pose.position = {0.0f, 0.0f, 4.0f};
    initial.projection = camera::Pinhole{90.0f};
    CameraPanel panel(initial, {800, 600});
    require(panel.navigate({.pan_x = 0.25f}), "Perspective pan was rejected");
    near(panel.settings().pose.position, {-2.0f, 0.0f, 4.0f}, "Pan scale at target distance");
    panel.reset();
    require(panel.navigate({.zoom = 1.0f}), "Dolly was rejected");
    near(panel.settings().pose.position.z, 4.0f * std::exp(-0.1f), "Dolly scale");
    near(std::get<camera::Pinhole>(panel.settings().projection).vertical_fov_degrees, 90.0f,
        "Dolly changed focal framing");

    auto orthographic = initial;
    orthographic.projection = camera::Orthographic{4.0f};
    panel.set_settings(orthographic);
    require(panel.navigate({.zoom = 1.0f}), "Orthographic zoom was rejected");
    near(panel.settings().pose.position, initial.pose.position, "Orthographic zoom moved the camera");
    near(std::get<camera::Orthographic>(panel.settings().projection).vertical_extent, 4.0f * std::exp(-0.1f),
        "Orthographic zoom scale");

    panel.reset();
    near(panel.settings().pose.position, initial.pose.position, "Reset lost initial pose");
    require(std::holds_alternative<camera::Pinhole>(panel.settings().projection), "Reset lost initial model");
    near(std::get<camera::Pinhole>(panel.settings().projection).vertical_fov_degrees, 90.0f, "Reset lost initial lens");
}

void check_invalid_edit()
{
    camera::Settings initial;
    CameraPanel panel(initial, {800, 600});
    auto invalid = initial;
    invalid.pose.target = invalid.pose.position;
    bool rejected = false;
    try { panel.set_settings(invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Invalid camera accepted");
    near(panel.settings().pose.target, initial.pose.target, "Invalid edit changed current settings");
    near(panel.prepared().forward, {0.0f, 0.0f, -1.0f}, "Invalid edit changed prepared camera");
    require(!panel.navigate({}), "No input produced an update");
}

void check_startup_config_reset()
{
    camera::Settings initial;
    initial.pose.position = {3.0f, 4.0f, 5.0f};
    initial.pose.target = {-1.0f, 0.5f, 1.0f};
    initial.pose.up = {0.0f, 0.0f, 1.0f};
    initial.projection = camera::Orthographic{7.5f};
    CameraPanel panel(initial, {800, 600});
    panel.set_settings(camera::Settings{});
    panel.reset();
    near(panel.settings().pose.position, initial.pose.position, "Reset lost startup position");
    near(panel.settings().pose.target, initial.pose.target, "Reset lost startup target");
    near(panel.settings().pose.up, initial.pose.up, "Reset lost startup up");
    require(std::holds_alternative<camera::Orthographic>(panel.settings().projection),
        "Reset lost startup projection");
    near(std::get<camera::Orthographic>(panel.settings().projection).vertical_extent, 7.5f,
        "Reset lost startup projection parameters");
}
} // namespace

int main()
{
    try
    {
        check_orbit_and_pan();
        check_projection_and_reset();
        check_invalid_edit();
        check_startup_config_reset();
        std::cout << "Camera controls: PASS\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
