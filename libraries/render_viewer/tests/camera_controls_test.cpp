#include "../src/camera_panel.hpp"
#include <renderer/render_viewer/session_frame_source.hpp>

#include <cuda_render_math/vector_geometry.hpp>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <stop_token>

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

void check_projection_switch_preserves_parameters()
{
    camera::Settings initial;
    initial.projection = camera::Pinhole{67.0f};
    CameraPanel panel(initial, {800, 600});
    require(panel.select_projection(camera::ProjectionKind::orthographic), "Orthographic switch was rejected");
    auto orthographic = panel.settings();
    orthographic.projection = camera::Orthographic{7.5f};
    panel.set_settings(orthographic);

    require(panel.select_projection(camera::ProjectionKind::pinhole), "Pinhole switch was rejected");
    near(std::get<camera::Pinhole>(panel.settings().projection).vertical_fov_degrees, 67.0f,
        "Projection switch lost the pinhole parameters");
    require(panel.select_projection(camera::ProjectionKind::orthographic), "Second orthographic switch was rejected");
    near(std::get<camera::Orthographic>(panel.settings().projection).vertical_extent, 7.5f,
        "Projection switch lost the orthographic parameters");

    panel.reset();
    near(std::get<camera::Pinhole>(panel.settings().projection).vertical_fov_degrees, 67.0f,
        "Reset lost the initial projection after switching");
}

// adapter の契約を GPU やウィンドウを作らずに検証する．
struct SessionWithoutCamera
{
    [[nodiscard]] CUcontext context() const { return nullptr; }
    [[nodiscard]] std::shared_ptr<const void> context_lifetime() const { return {}; }
    [[nodiscard]] renderer::ImageExtent extent() const { return {1280, 512}; }
    [[nodiscard]] std::uint32_t frame_slot_count() const { return 2; }
    [[nodiscard]] bool try_advance() { return false; }
    void wait_for_frame_slot(std::stop_token) {}
    [[nodiscard]] std::optional<renderer::gpu::SubmittedRGB32fImage> take_latest_image() { return std::nullopt; }
    [[nodiscard]] renderer::task_execution::MaintenanceStatus collect()
    { return renderer::task_execution::MaintenanceStatus::idle; }
};

struct SessionWithCamera : SessionWithoutCamera
{
    camera::Settings settings;
    explicit SessionWithCamera(camera::Settings initial) : settings(initial) {}
    [[nodiscard]] camera::Settings camera_settings() const { return settings; }
    void set_camera(const camera::Settings& next) { settings = next; }
};

struct SessionWithOnlyGetter : SessionWithoutCamera
{
    [[nodiscard]] camera::Settings camera_settings() const { return {}; }
};

struct SessionWithOnlySetter : SessionWithoutCamera
{
    void set_camera(const camera::Settings&) {}
};

static_assert(renderer::render_viewer::ViewerSession<SessionWithoutCamera>);
static_assert(renderer::render_viewer::ViewerSession<SessionWithCamera>);
static_assert(!renderer::render_viewer::ViewerSession<SessionWithOnlyGetter>);
static_assert(!renderer::render_viewer::ViewerSession<SessionWithOnlySetter>);

void check_source_camera_information()
{
    namespace rv = renderer::render_viewer;
    camera::Settings initial;
    initial.projection = camera::Orthographic{7.5f};
    rv::SessionFrameSource<SessionWithCamera> source(initial);
    const auto info = source.info();
    require(info.extent.width == 1280 && info.extent.height == 512,
        "SourceInfo did not preserve the session extent");
    require(info.camera.has_value(), "Camera support was not reported");
    CameraPanel panel(*info.camera, info.extent);
    near(panel.prepared().half_width, 9.375f, "Camera panel used the wrong image aspect ratio");

    auto next = initial;
    next.pose.position.x = next.pose.target.x = 3.0f;
    source.set_camera(next);
    near(source.info().camera->pose.position.x, 3.0f, "Camera settings were not forwarded to the session");

    rv::SessionFrameSource<SessionWithoutCamera> fixed_source;
    require(!fixed_source.info().camera, "A fixed source advertised camera controls");
    bool rejected = false;
    try { fixed_source.set_camera(initial); }
    catch (const std::logic_error&) { rejected = true; }
    require(rejected, "A fixed source accepted a camera update");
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
        check_projection_switch_preserves_parameters();
        check_source_camera_information();
        std::cout << "Camera controls: PASS\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
