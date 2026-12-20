#include <renderer/mesh_io/load_scene.hpp>
#include <renderer/optix_scene/surface_tables.hpp>
#include <renderer/optix_scene/triangle_scene.hpp>
#include <renderer/scene/tangent_space.hpp>
#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/kernel.hpp>
#include <cuda_driver_wrapper/module.hpp>

#include <array>
#include <cmath>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv)
{
    namespace cuda = cuda_driver_wrapper;
    using namespace renderer;
    try
    {
        if (argc != 4) throw std::invalid_argument("Expected module, model and image directory");
        auto source = mesh_io::load_scene(argv[2]);
        auto material = source.materials.at(source.geometry.instances.at(0).material_index);
        // 元材質は存在しない画像を参照する．未使用なのでロードされない．
        material.source_file = std::filesystem::path(argv[3]) / material.source_file.filename();
        for (auto& ref : material.textures) ref.source = "rgba.png";
        const auto first = static_cast<std::uint32_t>(source.materials.size());
        source.materials.push_back(material);
        // 同じメッシュを参照する二つ目の配置だけが接線を必要とする．
        std::erase_if(source.materials.back().textures, [](const auto& ref) {
            return ref.semantic == scene::TextureSemantic::normal;
        });
        for (auto& ref : material.textures)
        {
            if (ref.semantic != scene::TextureSemantic::roughness) continue;
            ref.source = "orientation.png";
            ref.channel = scene::TextureChannel::red;
        }
        material.metallic_roughness->roughness_y = 0.3f;
        source.materials.push_back(material);
        source.geometry.instances.at(0).material_index = first;
        source.geometry.instances.at(1).material_index = first + 1;
        scene::validate_scene(source);
        scene::prepare_tangents(source);

        cuda::initialize_driver();
        cuda::RetainPrimaryContext context(cuda::get_device(0));
        cuda::ScopedCurrentContext current(context.handle());
        cuda::Stream stream(context.handle());
        optix_backend::DeviceContext optix(context.handle());
        optix_scene::TriangleScene geometry(source.geometry, optix, stream);
        cuda::Module module(context.handle(), argv[1]);
        const auto kernel = cuda::get_kernel(module, "sample_materials");
        std::array<float, 20> values{};
        cuda::DeviceBuffer output(context.handle(), sizeof(values));
        optix_scene::SurfaceTables tables;
        tables.upload(source, geometry.meshes(), stream);
        auto view = tables.view();
        auto ptr = output.device_ptr();
        void* args[]{&view, &ptr};
        cuda::launch_kernel(kernel, {}, stream, args);
        cuda::synchronize_stream(stream);
        cuda::copy_device_to_host(std::as_writable_bytes(std::span(values)), output.view());

        // rgba.png は (64, 128, 255, 32)．色だけ sRGB 復号し，独立画像では左上の赤を読む．
        const float red = 0.2f * std::pow((64.0f / 255 + 0.055f) / 1.055f, 2.4f);
        const float alpha = 0.8f * 32 / 255;
        const std::array<float, 20> expected{
            red, alpha, 0.25f, 0.7f * 128 / 255, 1, static_cast<float>(first), 0, 0, 0.7f * 128 / 255, 1,
            red, alpha, 0.25f, 0.7f, 0, static_cast<float>(first + 1), 1, 1, 0.3f, 1};
        for (std::size_t i = 0; i < values.size(); ++i)
            if (!(std::abs(values[i] - expected[i]) < 0.001f))
                throw std::runtime_error("Material sample " + std::to_string(i)
                    + ": expected " + std::to_string(expected[i]) + ", got " + std::to_string(values[i]));
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
