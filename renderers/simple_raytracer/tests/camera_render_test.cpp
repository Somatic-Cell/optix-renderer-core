#include <renderer/simple_raytracer/render_session.hpp>
#include <renderer/simple_raytracer/config.hpp>

#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/event.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <variant>

#ifndef RENDERER_MODULE_DIRECTORY
#error RENDERER_MODULE_DIRECTORY is required
#endif

namespace
{

namespace camera = renderer::camera;
namespace cdw = cuda_driver_wrapper;

struct Case
{
    const char* name;
    camera::Projection projection;
    float x;
    float y;
    float z;
};

struct PixelPosition
{
    std::uint32_t x;
    std::uint32_t y;
};

struct ExpectedPixel
{
    std::array<double, 3> color;
    bool hits_triangle;
};

void require(bool condition, const std::string& message)
{
    if (!condition) throw std::runtime_error(message);
}

ExpectedPixel expected_pixel(const Case& test, renderer::ImageExtent extent, PixelPosition pixel)
{
    // この試験では視線を Z 軸に平行に固定する．期待値はカメラ実装を呼ばず，
    // 投影の式から三角形のある z = 0 平面との交点を直接求める．
    double half_height;
    if (const auto* orthographic = std::get_if<camera::Orthographic>(&test.projection))
    {
        half_height = static_cast<double>(orthographic->vertical_extent) / 2.0;
    }
    else
    {
        const double fov = std::get<camera::Pinhole>(test.projection).vertical_fov_degrees;
        half_height = std::abs(static_cast<double>(test.z))
            * std::tan(fov * std::numbers::pi_v<double> / 360.0);
    }
    const double nx = 2.0 * (pixel.x + 0.5) / extent.width - 1.0;
    const double ny = 1.0 - 2.0 * (pixel.y + 0.5) / extent.height;
    const double aspect = static_cast<double>(extent.width) / extent.height;
    // -Z 側から +Z を向く場合も Y-up を保つので，画面の右方向はワールドの -X になる．
    const double right_x = test.z > 0.0f ? 1.0 : -1.0;
    const double x = test.x + right_x * nx * aspect * half_height;
    const double y = test.y + ny * half_height;

    // 頂点 (-0.75, -0.65)，(0.75, -0.65)，(0, 0.75) の重心座標．
    const double w = (y + 0.65) / 1.4;
    const double v = (1.0 - w) / 2.0 + x / 1.5;
    const double u = 1.0 - v - w;
    const bool hit = u >= 0.0 && v >= 0.0 && w >= 0.0;
    // 頂点の巻き順から幾何法線は +Z となり，カメラが裏側でも同じ色になる．
    return hit ? ExpectedPixel{{0.5, 0.5, 1.0}, true}
               : ExpectedPixel{{0.02, 0.03, 0.05}, false};
}

camera::Settings settings_for(const Case& test)
{
    return {{{test.x, test.y, test.z}, {test.x, test.y, 0.0f}, {0.0f, 1.0f, 0.0f}}, test.projection};
}

void check_image(const renderer::gpu::SubmittedRGB32fImage& frame,
    const Case& test, renderer::ImageExtent extent)
{
    cdw::synchronize_event(frame.completion_event());

    // 各カメラで異なる輪郭を検出できるよう，辺から離れた内側・外側の画素を選ぶ．
    constexpr std::array<PixelPosition, 7> samples{{
        {48, 32}, {36, 32}, {50, 50}, {52, 54}, {48, 44}, {0, 0}, {95, 63}}};
    const auto image = frame.image();
    unsigned int hits = 0;
    unsigned int misses = 0;
    for (const auto pixel : samples)
    {
        renderer::RGB32f actual{};
        const auto offset = pixel.y * image.row_stride_bytes + pixel.x * sizeof(actual);
        cdw::copy_device_to_host(std::as_writable_bytes(std::span(&actual, 1)),
            cdw::subview(image.memory, offset, sizeof(actual)));
        const auto expected = expected_pixel(test, extent, pixel);
        const std::array<double, 3> actual_color{actual.r, actual.g, actual.b};
        for (std::size_t channel = 0; channel < actual_color.size(); ++channel)
        {
            require(std::isfinite(actual_color[channel])
                && std::abs(actual_color[channel] - expected.color[channel]) < 5.0e-5,
                std::string(test.name) + ": wrong RGB channel " + std::to_string(channel)
                    + " at (" + std::to_string(pixel.x) + ", " + std::to_string(pixel.y)
                    + "): actual=" + std::to_string(actual_color[channel])
                    + ", expected=" + std::to_string(expected.color[channel]));
        }
        if (expected.hits_triangle) ++hits;
        else ++misses;
    }
    require(hits != 0 && misses != 0, std::string(test.name) + ": insufficient foreground/background coverage");
    std::cout << "PASS: " << test.name << '\n';
}

void check_case(CUdevice device, const Case& test)
{
    renderer::simple_raytracer::SessionOptions options;
    options.extent = {96, 64};
    options.visualization = renderer::simple_raytracer::Visualization::geometric_normal;
    options.camera = settings_for(test);
    options.optix_validation = true;
    renderer::simple_raytracer::RenderSession session(device,
        renderer::simple_raytracer::module_path(u8"" RENDERER_MODULE_DIRECTORY),
        renderer::simple_raytracer::build_render_scene({}), options);
    require(session.try_advance(), std::string(test.name) + ": initial render was rejected");
    const auto frame = session.take_latest_image();
    require(frame.has_value(), std::string(test.name) + ": no image was published");
    check_image(*frame, test, options.extent);
}

void check_camera_updates(CUdevice device)
{
    namespace rt = renderer::simple_raytracer;
    const Case first{"update: initial", camera::Orthographic{2.0f}, 0.0f, 0.0f, 2.0f};
    const Case second{"update: pinhole", camera::Pinhole{45.0f}, -0.1f, 0.1f, 2.0f};
    const Case third{"update: back", camera::Orthographic{3.0f}, 0.2f, -0.15f, -2.0f};
    rt::SessionOptions options;
    options.extent = {96, 64};
    options.visualization = renderer::simple_raytracer::Visualization::geometric_normal;
    options.camera = settings_for(first);
    options.optix_validation = true;
    rt::RenderSession session(device, rt::module_path(u8"" RENDERER_MODULE_DIRECTORY),
        rt::build_render_scene({}), options);
    require(session.statistics().parameter_uploads == 0, "Parameters uploaded before acquiring a frame slot");

    // 最初の描画の完了を待たず，別のカメラで次のスロットへ投入する．
    require(session.try_advance(), "First update frame rejected");
    auto old = session.take_latest_image();
    require(old.has_value(), "First update frame missing");
    session.set_camera(settings_for(second));
    require(session.try_advance(), "Second update frame rejected");
    auto current = session.take_latest_image();
    require(current.has_value(), "Second update frame missing");

    session.set_camera(settings_for(third));
    require(!session.try_advance(), "Held frames were reused");
    require(session.statistics().parameter_uploads == 2 && session.statistics().render_launches == 2,
        "A refused render uploaded parameters");
    check_image(*old, first, options.extent);
    check_image(*current, second, options.extent);

    // 初期化の一時バッファを解放しても，更新用 pinned バッファは使用できる．
    require(session.collect() == renderer::task_execution::MaintenanceStatus::idle,
        "Initialization did not retire after a completed render");
    old.reset();
    require(session.try_advance(), "Released slot did not accept the latest camera");
    auto updated = session.take_latest_image();
    require(updated.has_value(), "Updated frame missing");
    check_image(*updated, third, options.extent);
    check_image(*current, second, options.extent);

    // もう一方のスロットにも，保留していた更新が適用される．
    current.reset();
    require(session.try_advance(), "Second slot did not accept the latest camera");
    current = session.take_latest_image();
    require(current.has_value(), "Second updated slot missing");
    check_image(*current, third, options.extent);
    const auto uploads = session.statistics().parameter_uploads;
    require(uploads == 4, "Dirty parameter slots were not updated exactly once");

    // 無効な設定を拒否しても，設定・準備済みカメラ・転送済みパラメータを維持する．
    auto invalid = settings_for(third);
    invalid.pose.target = invalid.pose.position;
    bool rejected = false;
    try { session.set_camera(invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Session accepted invalid camera settings");
    require(session.camera_settings().pose.target.z == 0.0f,
        "Rejected update changed the session camera settings");

    // 同じカメラでの再描画は，既に転送したパラメータを再利用する．
    updated.reset();
    require(session.try_advance(), "Unchanged camera render rejected");
    updated = session.take_latest_image();
    require(updated.has_value(), "Unchanged camera frame missing");
    check_image(*updated, third, options.extent);
    const auto statistics = session.statistics();
    require(statistics.parameter_uploads == uploads && statistics.render_launches == 5,
        "Unchanged camera caused an unnecessary parameter upload");
    require(statistics.pipeline_builds == 1 && statistics.gas_builds == 1 && statistics.ias_builds == 1
        && statistics.geometry_uploads == 1 && statistics.sbt_uploads == 1
        && statistics.frame_allocations == 2, "Camera update rebuilt persistent scene resources");
}

} // namespace

int main()
{
    try
    {
        cdw::initialize_driver();
        require(cdw::get_device_count() != 0, "A CUDA GPU is required");
        const auto device = cdw::get_device(0);
        const std::array<Case, 4> cases{{
            {"orthographic front", camera::Orthographic{2.0f}, 0.0f, 0.0f, 2.0f},
            {"orthographic back, shifted, wider", camera::Orthographic{3.0f}, 0.2f, -0.15f, -2.0f},
            {"pinhole front, shifted", camera::Pinhole{45.0f}, -0.1f, 0.1f, 2.0f},
            {"pinhole back, shifted, wider", camera::Pinhole{60.0f}, 0.15f, -0.1f, -2.0f}}};
        for (const auto& test : cases) check_case(device, test);
        check_camera_updates(device);
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Camera render test failed: " << error.what() << '\n';
        return 1;
    }
}
