#include <renderer/simple_raytracer/render_session.hpp>
#include <renderer/gpu/image_readback.hpp>
#include <renderer/mesh_io/load_scene.hpp>

#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace
{
namespace rt = renderer::simple_raytracer;
namespace cuda = cuda_driver_wrapper;
using Color = renderer::RGB32f;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

bool same_color(Color a, Color b)
{
    constexpr float tolerance = 1e-5f;
    return std::abs(a.r - b.r) < tolerance && std::abs(a.g - b.g) < tolerance
        && std::abs(a.b - b.b) < tolerance;
}

std::array<Color, 4> render_samples(rt::RenderSession& session, cuda::Stream& stream)
{
    require(session.try_advance(), "Mesh render was rejected");
    const auto frame = session.take_latest_image();
    require(frame.has_value(), "Mesh render produced no frame");
    const auto [width, height] = session.extent();
    renderer::gpu::RGB32fReadback readback(stream, width, height);
    readback.submit(frame->image(), frame->completion_event());
    readback.wait();
    const auto image = readback.view();

    // 81×41，垂直範囲 2.05 の正投影．1 画素が 0.05 に対応し，中央の画素中心は原点を通る．
    const auto pixel = [&](unsigned int x, unsigned int y) {
        Color color;
        std::memcpy(&color, image.bytes.data() + sizeof(Color) * (y * width + x), sizeof(Color));
        return color;
    };
    return {pixel(15, 19), pixel(40, 19), pixel(65, 19), pixel(40, 0)};
}

Color normal_color(float x, float y, float z)
{
    const float length = std::sqrt(x * x + y * y + z * z);
    return {0.5f * (1 + x / length), 0.5f * (1 + y / length), 0.5f * (1 + z / length)};
}

void check_scene()
{
    rt::SessionOptions options;
    options.extent = {81, 41};
    options.camera.projection = renderer::camera::Orthographic{2.05f};
    options.optix_validation = true;
    cuda::initialize_driver();
    rt::RenderSession session(cuda::get_device(0), rt::module_path(u8"" RENDERER_MODULE_DIRECTORY),
        renderer::mesh_io::load_scene("instances.gltf"), options);
    session.wait_idle();
    require(session.collect() == renderer::task_execution::MaintenanceStatus::idle,
        "Scene build is still pending");
    cuda::Stream stream(session.context());

    // 左右は同じメッシュの別の配置，中央は別メッシュ．
    const auto id = render_samples(session, stream);
    for (Color color : id)
        require(std::isfinite(color.r) && std::isfinite(color.g) && std::isfinite(color.b), "Non-finite ID image");
    constexpr Color background{0.02f, 0.03f, 0.05f};
    require(same_color(id[3], background), "Background color changed");
    require(same_color(id[0], id[2]) && !same_color(id[0], background),
        "Instances of the same mesh must have the same ID color");
    require(!same_color(id[0], id[1]) && !same_color(id[1], background),
        "Different meshes must have different ID colors");

    session.set_visualization(rt::Visualization::instance_id);
    const auto instances = render_samples(session, stream);
    require(!same_color(instances[0], instances[2]),
        "Different placements of shared geometry must have different instance ID colors");

    session.set_visualization(rt::Visualization::geometric_normal);
    const auto normals = render_samples(session, stream);
    // 左の前面は z = 0.34 + 0.5 x，中央は +Z．右は左を鏡映・非一様拡縮して Z 軸回りに 90 度回す．
    require(same_color(normals[0], normal_color(-0.5f, 0, 1)), "Wrong left geometric normal");
    require(same_color(normals[1], normal_color(0, 0, 1)), "Wrong center geometric normal");
    require(same_color(normals[2], normal_color(0, 0.5f / 0.7f, 1.0f / 0.9f)),
        "World normal must follow the inverse transpose of the instance transform");
    require(same_color(normals[3], background), "Normal mode changed the background");

    const auto statistics = session.statistics();
    require(statistics.gas_builds == 2 && statistics.ias_builds == 1,
        "Three placements of two meshes require two GAS builds and one IAS build");
    require(statistics.light_table_builds == 0 && statistics.light_table_bytes == 0,
        "ID and normal visualization must not build light sampling tables");
}
} // namespace

int main()
{
    try { check_scene(); }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
