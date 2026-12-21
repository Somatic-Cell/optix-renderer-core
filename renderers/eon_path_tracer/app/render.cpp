#include "config.hpp"
#include "launch_params.hpp"
#include <renderer/app_support/gpu_device.hpp>
#include <renderer/image_io/exr_writer.hpp>
#include <renderer/optix_backend/triangle_shader_binding_table.hpp>
#include <renderer/optix_scene/surface_tables.hpp>
#include <renderer/optix_scene/triangle_scene.hpp>
#include <renderer/scene_io/build_scene.hpp>
#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/event.hpp>
#include <cuda_driver_wrapper/read_binary_file.hpp>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace renderer::eon_path_tracer
{
namespace
{
namespace cuda = cuda_driver_wrapper;
namespace fs = std::filesystem;
static_assert(std::is_trivially_copyable_v<LaunchParams> && std::is_trivially_copyable_v<Pixel>);

void check_scene(const scene::Scene& source)
{
    scene::validate_scene(source);
    if (source.unimported_light_count)
        throw std::invalid_argument("Specify lighting in the config, not in the model");
    for (const auto& instance : source.geometry.instances)
    {
        const auto& m = source.materials[instance.material_index];
        const auto r = m.reflectance;
        if (m.requires_override || m.model_error() || !m.eon_roughness || instance.uses_vertex_colors
            || !m.textures.empty() || !m.base_color_texture.empty() || m.has_non_constant_parameters()
            || m.emission.x != 0 || m.emission.y != 0 || m.emission.z != 0
            || !(r.x >= 0 && r.x <= 1 && r.y >= 0 && r.y <= 1 && r.z >= 0 && r.z <= 1))
            throw std::invalid_argument("Use a constant, non-emitting EON material override for '" + m.name + "'");
    }
}

void save_result(const Config& c, const fs::path& stem, const std::string& method,
    unsigned spp, double ms, std::span<const Pixel> pixels, std::ostream& csv)
{
    const auto [w, h] = c.extent;
    RGB32fImage image{w, h, {}};
    image.pixels.resize(pixels.size());
    const auto write = [&](const char* name, Moments Pixel::*field)
    {
        for (std::size_t i = 0; i < pixels.size(); ++i)
        {
            const auto& s = pixels[i].*field;
            if (!is_all_finite(s.mean) || !std::isfinite(s.m2))
                throw std::runtime_error("Nonfinite sample statistics at pixel " + std::to_string(i));
            image.pixels[i] = {s.mean.x, s.mean.y, s.mean.z};
        }
        auto file = stem;
        file += "_" + method + "_" + name + ".exr";
        image_io::write_exr(file, image);

        // 各画素でパス標本の分散を求め，指定した矩形と RGB にわたって平均する．
        const auto report = [&](const char* region, Region area)
        {
            double sum = 0, m2 = 0;
            for (unsigned y = area.y; y < area.y + area.height; ++y)
                for (unsigned x = area.x; x < area.x + area.width; ++x)
                {
                    const auto& s = pixels[std::size_t{y} * w + x].*field;
                    sum += double(s.mean.x) + s.mean.y + s.mean.z;
                    m2 += (std::max)(0.0f, s.m2);
                }
            const double channels = 3.0 * area.width * area.height;
            csv << method << ',' << name << ',' << region << ',' << spp << ','
                << c.max_bounces << ',' << c.seed << ',' << ms << ',' << sum / channels << ',';
            if (spp > 1)
            {
                const double variance = m2 / (channels * (spp - 1));
                csv << variance << ',' << std::sqrt(variance / spp);
            }
            else csv << ',';
            csv << '\n';
        };
        report("full", {0, 0, w, h});
        if (c.roi) report("roi", *c.roi);
    };
    write("beauty", &Pixel::beauty);
    write("indirect", &Pixel::indirect);
    if (c.write_variance)
    {
        // CSV と同じ 1 経路の標本分散をグレースケールで保存．GPU 側にバッファを追加しない．
        const double channels = 3.0 * (spp - 1);
        for (std::size_t i = 0; i < pixels.size(); ++i)
        {
            const float v = static_cast<float>((std::max)(0.0f, pixels[i].beauty.m2) / channels);
            image.pixels[i] = {v, v, v};
        }
        auto file = stem;
        file += "_" + method + "_beauty_variance.exr";
        image_io::write_exr(file, image);
    }
    csv.flush();
}
} // namespace

int run(const std::filesystem::path& path, const std::filesystem::path& modules)
{
    const auto c = load_config(path);
    const auto camera_data = camera::prepare_camera(c.camera, c.extent);
    const auto light = c.light ? emitter::prepare_rectangle(*c.light) : emitter::Rectangle{};
    const auto source = scene_io::build_scene(c.scene);
    check_scene(source);
    const auto device = app_support::initialize_cli_device(c.device, modules, std::cout);
    cuda::RetainPrimaryContext primary(device);
    const auto context = primary.handle();
    cuda::ScopedCurrentContext current(context);
    cuda::Stream stream(context);
    optix_backend::DeviceContext optix(context, c.device.optix_validation);
    const auto module = cuda::read_binary_file(modules / u8"" RENDERER_EON_PATH_TRACER_MODULE_PATH);
    constexpr optix_backend::TriangleHitgroup hitgroups[] = {{.closest_hit = "__closesthit__eon"}};
    optix_scene::TriangleScene geometry(source.geometry, optix, stream,
        [](const scene::MeshInstance&) { return 0u; });
    optix_scene::SurfaceTables surfaces;
    surfaces.upload(source, geometry.meshes(), stream);
    cuda::synchronize_stream(stream);
    geometry.release_build_inputs();
    surfaces.release_upload();

    const auto [width, height] = c.extent;
    const auto n = std::size_t{width} * height;
    std::vector<Pixel> pixels(n);
    cuda::DeviceBuffer results(context, n * sizeof(Pixel));
    cuda::DeviceBuffer parameters(context, sizeof(LaunchParams));
    cuda::Event start(context, CU_EVENT_DEFAULT), stop(context, CU_EVENT_DEFAULT);
    auto stem = c.output.path;
    stem.replace_extension();
    if (c.target_gpu_ms) stem += "_t" + std::to_string(*c.target_gpu_ms) + "ms";
    else stem += "_s" + std::to_string(c.spp);
    stem += "_b" + std::to_string(c.max_bounces) + "_seed" + std::to_string(c.seed);
    if (!stem.parent_path().empty()) fs::create_directories(stem.parent_path());
    auto csv_path = stem;
    if (c.integrator) csv_path += *c.integrator == Integrator::pt ? "_pt" : "_nee_mis";
    for (const auto& [name, sampler] : samplers)
        if (c.sampler == sampler) csv_path += "_" + std::string(name);
    csv_path += "_stats.csv";
    std::ofstream csv;
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(csv_path);
    csv.precision(12);
    csv << "method,image,region,spp,max_bounces,seed,gpu_ms,mean_channel,mean_sample_variance,estimated_rmse\n";

    // all では連続する 3 seed で各サンプラが先頭，中間，末尾を一度ずつ担当する．
    constexpr auto sampler_count = samplers.size() - 1;
    static_assert(samplers.back().second == Sampler::all);
    const auto offset = c.sampler == Sampler::all ? (c.seed % sampler_count + sampler_count - 1) % sampler_count : 0;
    for (std::size_t i = 0; i < sampler_count; ++i)
    {
        const auto& [name, sampler] = samplers[(i + offset) % sampler_count];
        // sampler を省略した既存 JSON は従来通り二手法だけを実行する．
        if (!c.sampler && sampler == Sampler::atc5_t0_safe) continue;
        if (c.sampler && *c.sampler != Sampler::all && *c.sampler != sampler) continue;

        const auto raygen = (c.environment ? "__raygen__env_" : "__raygen__") + std::string(name);
        optix_backend::TrianglePipeline pipeline(optix, module,
            {raygen.c_str(), "__miss__black", hitgroups, 10});
        optix_backend::TriangleShaderBindingTable sbt;
        sbt.upload(pipeline, stream);
        cuda::synchronize_stream(stream);
        sbt.release_upload();

        for (auto integrator : {Integrator::pt, Integrator::nee_mis})
        {
            if (c.integrator && *c.integrator != integrator) continue;
            const auto method = (integrator == Integrator::pt ? "pt_" : "nee_mis_") + std::string(name);
            const auto launch = [&](std::uint64_t seed, unsigned first, unsigned count)
            {
                const LaunchParams p{reinterpret_cast<Pixel*>(results.device_ptr()), width, height,
                    geometry.handle(), surfaces.view(), camera_data, light, seed, c.max_bounces,
                    first, count, integrator, c.environment.value_or(Environment{})};
                cuda::copy_host_to_device(parameters.view(), std::as_bytes(std::span(&p, 1)));
                cuda::record_event(start, stream);
                optix_backend::check_optix(optixLaunch(pipeline.handle(), stream.handle(),
                    parameters.device_ptr(), sizeof(p), &sbt.table(), width, height, 1), "optixLaunch");
                cuda::record_event(stop, stream);
                cuda::synchronize_event(stop);
                return cuda::elapsed_time_ms(start, stop);
            };
            const auto measure = [&](std::uint64_t seed, unsigned spp)
            {
                double ms = 0;
                for (unsigned first = 0; first < spp; )
                {
                    const unsigned count = (std::min)(4u, spp - first);
                    ms += launch(seed, first, count);
                    first += count;
                }
                return ms;
            };

            // 各 measure の first = 0 で統計を初期化する．本番の経路長で終了条件を変えない．
            launch(c.seed, 0, 1);
            unsigned spp = c.spp;
            auto output = stem;
            if (c.target_gpu_ms)
            {
                const double pilot = measure(c.seed ^ (std::uint64_t{1} << 63), c.spp);
                if (!(pilot > 0.0)) throw std::runtime_error("Invalid pilot timing");
                const double estimate = std::round(*c.target_gpu_ms * double(c.spp) / pilot);
                if (!(estimate >= 2 && estimate <= (std::numeric_limits<unsigned>::max)()))
                    throw std::runtime_error("Cannot estimate a valid spp count. Check target_gpu_ms.");
                spp = static_cast<unsigned>(estimate);
                output += "_s" + std::to_string(spp);
            }
            std::cout << "Rendering " << method << " (" << spp << " spp)" << std::endl;
            const double ms = measure(c.seed, spp);
            cuda::copy_device_to_host(std::as_writable_bytes(std::span(pixels)), results.view());
            save_result(c, output, method, spp, ms, pixels, csv);
            std::cout << method << "  " << ms << " ms (GPU)\n";
        }
    }
    csv.close();
    std::cout << "Saved " << csv_path << '\n';
    return EXIT_SUCCESS;
}
} // namespace renderer::eon_path_tracer
