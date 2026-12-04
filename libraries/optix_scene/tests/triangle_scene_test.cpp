#include <renderer/optix_scene/triangle_scene.hpp>
#include <renderer/scene/triangle_scene.hpp>
#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <array>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>

namespace
{
namespace cuda = cuda_driver_wrapper;
using cuda_render_math::vec3f;

template<class T, std::size_t Count>
std::array<T, Count> read_device(CUcontext context, const T* address)
{
    std::array<T, Count> result{};
    auto bytes = std::as_writable_bytes(std::span(result));
    cuda::copy_device_to_host(bytes, {context, reinterpret_cast<CUdeviceptr>(address), bytes.size()});
    return result;
}

void check_geometry()
{
    cuda::initialize_driver();
    cuda::RetainPrimaryContext context(cuda::get_device(0));
    renderer::optix_backend::DeviceContext optix(context.handle(), true);
    cuda::Stream stream(context.handle());

    renderer::scene::TriangleScene host;
    host.meshes.push_back({{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}, {{0, 1, 2}}});
    host.meshes.push_back({{{2, 0, 0}, {2, 1, 0}, {2, 0, 1}}, {{2, 0, 1}}});
    host.instances = {{0, {}}, {1, {}}};

    // 1 メッシュに 2 レコードを割り当てるレンダラを想定する．
    renderer::optix_scene::TriangleScene scene(host, optix, stream, 2);
    host = {};
    scene.release_build_inputs();
    const auto meshes = scene.meshes();
    if (!scene.handle() || meshes.size() != 2)
        throw std::runtime_error("Missing IAS or mesh views");

    // 一時バッファを解放した後も，各メッシュの頂点・添字・面法線を参照できる．
    const auto& mesh = meshes[1];
    if (mesh.vertex_count != 3 || mesh.triangle_count != 1)
        throw std::runtime_error("Incorrect mesh view dimensions");
    const auto positions = read_device<vec3f, 3>(context.handle(), mesh.positions);
    const auto indices = read_device<std::uint32_t, 3>(context.handle(), mesh.vertex_indices);
    const auto normals = read_device<vec3f, 1>(context.handle(), mesh.geometric_normals);
    if (positions[1].x != 2 || positions[1].y != 1 || positions[1].z != 0
        || indices != std::array<std::uint32_t, 3>{2, 0, 1}
        || normals[0].x != 1 || normals[0].y != 0 || normals[0].z != 0)
        throw std::runtime_error("Mesh view refers to incorrect geometry");
}
} // namespace

int main()
{
    try { check_geometry(); }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
