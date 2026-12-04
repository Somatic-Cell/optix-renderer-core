#include <renderer/direct_lighting/render_session.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/event.hpp>

#include <cmath>
#include <iostream>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
namespace dl = renderer::direct_lighting;
namespace cuda = cuda_driver_wrapper;
using cuda_render_math::vec3f;
using renderer::emitter::RectangleSettings;

// この試験では画像を 1 行に限り，表示用の変換を通さず線形 RGB を読み取る．
std::vector<renderer::RGB32f> render_row(CUdevice device, const dl::SessionOptions& options)
{
    dl::RenderSession session(device, dl::module_path(u8"" RENDERER_MODULE_DIRECTORY), options);
    if (!session.try_advance()) throw std::runtime_error("First render was rejected");
    const auto frame = session.take_latest_image();
    if (!frame) throw std::runtime_error("No frame was published");
    cuda::synchronize_event(frame->completion_event());

    std::vector<renderer::RGB32f> colors(options.extent.width);
    const auto row = std::as_writable_bytes(std::span(colors));
    cuda::copy_device_to_host(row, cuda::subview(frame->image().memory, 0, row.size()));
    return colors;
}

void check_rgb(renderer::RGB32f actual, vec3f expected, float relative_tolerance, const char* name)
{
    const auto check = [&](float value, float reference)
    {
        if (!(std::abs(value - reference) <= std::abs(reference) * relative_tolerance))
            throw std::runtime_error(std::string(name) + ": actual=" + std::to_string(value)
                + ", expected=" + std::to_string(reference));
    };
    check(actual.r, expected.x);
    check(actual.g, expected.y);
    check(actual.b, expected.z);
}

// 水平な矩形から水平面への積分．GPU の点列，矩形サンプラ，BSDF を使わず，
// 倍精度の複合中点則で (1/π) ∫ h²/r⁴ dA を直接計算する．
double diffuse_factor(const RectangleSettings& light, vec3f receiver)
{
    constexpr unsigned int count = 128;
    const double h = light.center.y - receiver.y;
    const double dx = 2.0 * light.half_u.x / count;
    const double dz = 2.0 * light.half_v.z / count;
    const double x0 = light.center.x - receiver.x - light.half_u.x;
    const double z0 = light.center.z - receiver.z - light.half_v.z;
    double sum = 0.0;
    for (unsigned int j = 0; j < count; ++j)
        for (unsigned int i = 0; i < count; ++i)
        {
            const double x = x0 + (i + 0.5) * dx;
            const double z = z0 + (j + 0.5) * dz;
            const double r2 = h*h + x*x + z*z;
            sum += h*h / (r2*r2);
        }
    return sum * dx * dz / std::numbers::pi_v<double>;
}

vec3f reference_radiance(const dl::Settings& lighting, vec3f receiver)
{
    vec3f result{};
    for (const auto& light : lighting.lights)
        result += cwise_mul(lighting.reflectance, light.color)
            * static_cast<float>(light.radiance_scale * diffuse_factor(light, receiver));
    return result;
}

void check_floor(CUdevice device)
{
    dl::SessionOptions options;
    options.extent = {1, 1};
    options.optix_validation = true;
    options.camera.projection = renderer::camera::Orthographic{};
    const vec3f receiver{0.25f, 0.0f, -0.125f};
    // 対角線を避けた受光点を，遮蔽板より低い位置から観測する．
    options.camera.pose = {receiver + vec3f{0.0f, 0.375f, 2.0f}, receiver, {0, 1, 0}};
    options.lighting.light_samples = 1024;
    options.lighting.reflectance = {0.6f, 0.3f, 0.8f};
    options.lighting.lights = {
        {{-0.75f, 1.5f, 0.0f}, {0.5f, 0, 0}, {0, 0, 0.4f}, {1.0f, 0.4f, 0.1f}, 28.0f},
        {{ 1.25f, 1.5f, 0.0f}, {0.4f, 0, 0}, {0, 0, 0.3f}, {0.2f, 0.5f, 1.0f}, 40.0f}
    };
    const auto expected = reference_radiance(options.lighting, receiver);
    check_rgb(render_row(device, options).front(), expected, 0.04f, "Two visible lights");

    // 床の三角形の共有辺から出発するシャドウレイも，床自身に遮られない．
    auto edge = options;
    edge.camera.pose = {{0, 0.375f, 0}, {0, 0, 0}, {0, 0, 1}};
    check_rgb(render_row(device, edge).front(), reference_radiance(edge.lighting, {}), 0.04f,
        "Visibility at shared receiver edge");

    // 受光点と光源の間を覆う非発光の矩形．光源 2 枚を残して可視性だけを変える．
    options.lighting.lights.push_back(
        {{0.0f, 0.75f, 0.0f}, {2, 0, 0}, {0, 0, 2}, {1, 1, 1}, 0.0f});
    check_rgb(render_row(device, options).front(), {}, 0.0f, "Occluded lights");
    options.lighting.visibility = false;
    check_rgb(render_row(device, options).front(), expected, 0.04f, "Visibility disabled");
}

void check_emitter_faces(CUdevice device)
{
    dl::SessionOptions options;
    options.extent = {2, 1};
    options.optix_validation = true;
    options.camera.projection = renderer::camera::Orthographic{0.5f};
    options.lighting.lights = {
        {{0, 1, 0}, {0.6f, 0, 0}, {0, 0, 0.6f}, {1.0f, 0.25f, 0.5f}, 4.0f}
    };
    // 左右の画素が矩形の別々の三角形を捉える．表からは同じ Le が届き，裏からは黒になる．
    for (const float camera_y : {0.5f, 2.0f})
    {
        options.camera.pose = {{0, camera_y, 0}, {0, 1, 0}, {0, 0, 1}};
        const auto expected = camera_y < 1.0f ? vec3f{4, 1, 2} : vec3f{};
        for (const auto pixel : render_row(device, options))
            check_rgb(pixel, expected, 0.0f, "One-sided emitter across both triangles");
    }
}
} // namespace

int main()
try
{
    cuda::initialize_driver();
    const auto device = cuda::get_device(0);
    check_floor(device);
    check_emitter_faces(device);
    return 0;
}
catch (const std::exception& error)
{
    std::cerr << "Direct lighting test failed: " << error.what() << '\n';
    return 1;
}
