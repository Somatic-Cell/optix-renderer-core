#include <renderer/camera/settings.hpp>

#include <cuda_render_math/vector_geometry.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{

namespace camera = renderer::camera;
namespace math = cuda_render_math;

void require(bool condition, const char* message)
{
    if (!condition)
    {
        throw std::runtime_error(message);
    }
}

void require_near(float actual, float expected, const char* message)
{
    require(std::isfinite(actual) && std::abs(actual - expected) <= 2.0e-6f, message);
}

void require_near(math::vec3f actual, math::vec3f expected, const char* message)
{
    require_near(actual.x, expected.x, message);
    require_near(actual.y, expected.y, message);
    require_near(actual.z, expected.z, message);
}

template<class F>
void rejects(F&& operation, std::string_view field)
{
    try
    {
        operation();
    }
    catch (const std::invalid_argument& error)
    {
        require(std::string_view(error.what()).find(field) != std::string_view::npos,
            "Invalid camera error must name the affected field");
        return;
    }
    throw std::runtime_error("Expected invalid camera settings to be rejected");
}

void pinhole_projection()
{
    camera::Settings settings;
    settings.projection = camera::Pinhole{90.0f};
    const auto prepared = camera::prepare_camera(settings, {400, 200});
    const auto center = camera::generate_ray(prepared, 200.0f, 100.0f);
    require_near(center.origin, {0.0f, 0.0f, 2.0f}, "Pinhole origin");
    require_near(center.direction, {0.0f, 0.0f, -1.0f}, "Pinhole center direction");

    const auto upper_left = camera::generate_ray(prepared, 0.0f, 0.0f);
    const auto lower_right = camera::generate_ray(prepared, 400.0f, 200.0f);
    const float inverse_length = 1.0f / std::sqrt(6.0f);
    require_near(upper_left.origin, center.origin, "Pinhole shares one origin");
    require_near(upper_left.direction,
        math::vec3f{-2.0f, 1.0f, -1.0f} * inverse_length, "Pinhole upper-left ray");
    require_near(lower_right.direction,
        math::vec3f{2.0f, -1.0f, -1.0f} * inverse_length, "Pinhole lower-right ray");
    require_near(math::length(upper_left.direction), 1.0f, "Pinhole ray is normalized");

    const auto top = camera::generate_ray(prepared, 200.0f, 0.0f);
    require_near(top.direction.y / -top.direction.z, 1.0f, "Vertical FOV is measured vertically");
    const auto narrow = camera::prepare_camera(settings, {100, 200});
    const auto narrow_top = camera::generate_ray(narrow, 50.0f, 0.0f);
    require_near(narrow_top.direction, top.direction, "Aspect ratio preserves vertical FOV");
}

void orthographic_projection()
{
    camera::Settings settings;
    settings.projection = camera::Orthographic{};
    const auto prepared = camera::prepare_camera(settings, {800, 600});
    const auto center = camera::generate_ray(prepared, 400.0f, 300.0f);
    require_near(center.origin, settings.pose.position, "Orthographic center origin");
    require_near(center.direction, {0.0f, 0.0f, -1.0f}, "Orthographic center direction");

    // triangle の旧レイ生成式と，画像上の同じ位置を指すことを確かめる．
    for (const auto raster : {math::vec2f{0.5f, 0.5f}, math::vec2f{123.25f, 456.75f},
             math::vec2f{799.5f, 599.5f}})
    {
        const auto ray = camera::generate_ray(prepared, raster.x, raster.y);
        const float old_x = (2.0f * raster.x / 800.0f - 1.0f) * (800.0f / 600.0f);
        const float old_y = 1.0f - 2.0f * raster.y / 600.0f;
        require_near(ray.origin, {old_x, old_y, 2.0f}, "Legacy orthographic framing");
        require_near(ray.direction, center.direction, "Orthographic rays are parallel");
    }
    const auto upper_left = camera::generate_ray(prepared, 0.0f, 0.0f);
    require_near(upper_left.origin, {-4.0f / 3.0f, 1.0f, 2.0f}, "Orthographic upper-left origin");
}

void camera_pose()
{
    camera::Settings settings;
    settings.pose = {{3.0f, 4.0f, 5.0f}, {-1.0f, 2.0f, -3.0f}, {0.0f, 2.0f, 0.0f}};
    const auto prepared = camera::prepare_camera(settings, {200, 200});
    const auto center = camera::generate_ray(prepared, 100.0f, 100.0f);
    const math::vec3f expected_forward = math::vec3f{-4.0f, -2.0f, -8.0f} / std::sqrt(84.0f);
    require_near(center.origin, settings.pose.position, "Pose controls ray origin");
    require_near(center.direction, expected_forward, "Pose center points toward target");
    require_near(math::length(prepared.right), 1.0f, "Right basis is normalized");
    require_near(math::length(prepared.up), 1.0f, "Up basis is normalized");
    require_near(math::dot(prepared.right, prepared.up), 0.0f, "Right and up are orthogonal");
    require_near(math::dot(prepared.up, prepared.forward), 0.0f, "Up and forward are orthogonal");
    require_near(math::cross(prepared.right, prepared.up), -prepared.forward, "Camera basis is right-handed");
    require(math::dot(prepared.up, settings.pose.up) > 0.0f, "Up hint preserves the upper side");

    // up に視線と平行な成分を加えても，カメラのロールは変わらない．
    settings.pose.up += (settings.pose.target - settings.pose.position) * 2.0f;
    const auto equivalent = camera::prepare_camera(settings, {200, 200});
    require_near(equivalent.up, prepared.up, "Up hint is projected onto the image plane");
    require_near(equivalent.right, prepared.right, "Up hint preserves roll");
}

void invalid_settings()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    rejects([] { static_cast<void>(camera::prepare_camera({}, {0, 10})); }, "width");
    rejects([] { static_cast<void>(camera::prepare_camera({}, {10, 0})); }, "height");
    for (const float fov : {0.0f, -1.0f, 180.0f, 181.0f, nan, infinity})
    {
        camera::Settings settings;
        settings.projection = camera::Pinhole{fov};
        rejects([&] { static_cast<void>(camera::prepare_camera(settings, {10, 10})); }, "vertical_fov_degrees");
    }
    for (const float extent : {0.0f, -1.0f, nan, infinity})
    {
        camera::Settings settings;
        settings.projection = camera::Orthographic{extent};
        rejects([&] { static_cast<void>(camera::prepare_camera(settings, {10, 10})); }, "vertical_extent");
    }

    camera::Settings settings;
    settings.pose.target = settings.pose.position;
    rejects([&] { static_cast<void>(camera::prepare_camera(settings, {10, 10})); }, "pose.target");
    for (const auto up : {math::vec3f{}, math::vec3f{0.0f, 0.0f, 1.0f},
             math::vec3f{0.0f, 0.0f, -2.0f}, math::vec3f{nan, 1.0f, 0.0f}})
    {
        settings = {};
        settings.pose.up = up;
        rejects([&] { static_cast<void>(camera::prepare_camera(settings, {10, 10})); }, "pose.up");
    }
    settings = {};
    settings.pose.position.x = infinity;
    rejects([&] { static_cast<void>(camera::prepare_camera(settings, {10, 10})); }, "pose.position");
    settings = {};
    settings.pose.target.y = nan;
    rejects([&] { static_cast<void>(camera::prepare_camera(settings, {10, 10})); }, "pose.target");
}

void numeric_limits()
{
    const float largest = (std::numeric_limits<float>::max)();
    camera::Settings settings;
    settings.pose.position = {largest, 0.0f, 0.0f};
    settings.pose.target = {-largest, 0.0f, 0.0f};
    const auto prepared = camera::prepare_camera(settings, {10, 10});
    require_near(camera::generate_ray(prepared, 5.0f, 5.0f).direction,
        {-1.0f, 0.0f, 0.0f}, "Pose preparation avoids float subtraction overflow");

    settings = {};
    settings.projection = camera::Pinhole{std::nextafter(180.0f, 0.0f)};
    // 高速な normalize を使う生成部でも，有効な最大 FOV と最大アスペクト比を扱える．
    for (const auto target : {math::vec3f{}, math::vec3f{1.0f, -2.0f, -3.0f}})
    {
        settings.pose.target = target;
        const auto wide = camera::prepare_camera(settings, {(std::numeric_limits<std::uint32_t>::max)(), 1});
        const auto ray = camera::generate_ray(wide, 0.0f, 0.0f);
        require(math::is_all_finite(ray.direction), "Largest supported FOV and aspect produce finite rays");
        require_near(math::length(ray.direction), 1.0f, "Largest supported FOV ray is normalized");
    }

    settings = {};
    settings.projection = camera::Pinhole{std::numeric_limits<float>::denorm_min()};
    rejects([&] { static_cast<void>(camera::prepare_camera(settings, {1, 1})); }, "vertical");
    settings.projection = camera::Orthographic{std::numeric_limits<float>::denorm_min()};
    rejects([&] { static_cast<void>(camera::prepare_camera(settings, {1, 1})); }, "vertical");

    settings.projection = camera::Orthographic{largest};
    rejects([&] { static_cast<void>(camera::prepare_camera(settings, {10, 1})); }, "horizontal");
    settings.pose.position = {largest, 0.0f, 2.0f};
    settings.pose.target = {largest, 0.0f, 0.0f};
    rejects([&] { static_cast<void>(camera::prepare_camera(settings, {1, 1})); }, "origins");
}

} // namespace

int main()
{
    try
    {
        pinhole_projection();
        orthographic_projection();
        camera_pose();
        invalid_settings();
        numeric_limits();
        std::cout << "Camera projection, pose, validation and numeric limits passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Camera test failed: " << error.what() << '\n';
        return 1;
    }
}
