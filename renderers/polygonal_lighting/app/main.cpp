#include "eon_comparison.hpp"
#include <renderer/app_support/cli.hpp>
#include <renderer/app_support/gpu_device.hpp>
#include <renderer/app_support/render_cli_image.hpp>
#include <renderer/image_processing/output_transform.hpp>
#include <renderer/polygonal_lighting/config.hpp>
#include <renderer/polygonal_lighting/render_session.hpp>
#include <renderer/scene_io/build_scene.hpp>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <numeric>
#include <vector>
#include <filesystem>
#include <iostream>
#include <stdexcept>

#ifndef RENDERER_MODULE_DIRECTORY
#error RENDERER_MODULE_DIRECTORY must be supplied by the build system
#endif

namespace
{
// Viewer と分離した固定条件の反復計測．計測中はダウンロードや保存を行わない．
void benchmark(renderer::polygonal_lighting::RenderSession& session,
    const renderer::polygonal_lighting::RenderConfig& config)
{
    namespace pl = renderer::polygonal_lighting;
    const auto count = config.renderer.benchmark_frames;
    if (!count) return;
    constexpr unsigned int warmup = 10;
    const auto measure = [&]
    {
        if (!session.try_advance() || !session.take_latest_image())
            throw std::logic_error("Benchmark submission failed");
        session.wait_idle();
        return session.last_gpu_ms().value();
    };
    std::vector<float> times(count);
    for (unsigned int i = 0; i < warmup; ++i) measure();
    for (float& t : times) t = measure();

    auto path = config.output.path;
    path += ".gpu.csv";
    if (!path.parent_path().empty()) std::filesystem::create_directories(path.parent_path());
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path);
    out.precision(9);
    const bool reference = session.method() == pl::Method::reference;
    const bool kt = session.method() == pl::Method::kt2025;
    const auto method = reference ? "reference" : kt ? "kt2025"
        : session.method() == pl::Method::cltc ? "cltc"
        : session.method() == pl::Method::cltc_uniform ? "cltc_uniform" : "ltc";
    const auto size = session.extent();
    out << "method,width,height,samples_per_light,seed,warmup,pass,gpu_ms";
    if (config.medium)
        out << ",quadrature_intervals,quadrature,g,volume_only,miss_distance"
               ",sigma_t_r,sigma_t_g,sigma_t_b,albedo_r,albedo_g,albedo_b";
    out << '\n';
    for (std::size_t i = 0; i < times.size(); ++i)
    {
        out << method << ',' << size.width << ',' << size.height << ','
            << (reference ? config.renderer.sampling.samples_per_light : 0) << ',' << config.renderer.sampling.seed
            << ',' << warmup << ',' << i + 1 << ',' << times[i];
        if (config.medium)
        {
            const auto& m = *config.medium;
            if (kt)
                out << ',' << m.quadrature_intervals << ','
                    << (m.quadrature == pl::Quadrature::trapezoid ? "trapezoid" : "left");
            else
                out << ",,";
            out << ',' << m.g << ',' << m.volume_only << ',' << m.miss_distance
                << ',' << m.sigma_t.x << ',' << m.sigma_t.y << ',' << m.sigma_t.z
                << ',' << m.albedo.x << ',' << m.albedo.y << ',' << m.albedo.z;
        }
        out << '\n';
    }
    out.close();

    std::sort(times.begin(), times.end());
    const auto n = times.size();
    const auto median = (times[(n - 1) / 2] + times[n / 2]) * 0.5f;
    std::cout << "OptiX GPU (" << method << ", " << n << " passes after " << warmup
        << " warmup) median " << median << " ms, mean "
        << std::accumulate(times.begin(), times.end(), 0.0) / static_cast<double>(n)
        << " ms, p95 " << times[n - 1 - n / 20] << " ms\nSaved: " << path << '\n';
}

int render_image(const std::filesystem::path& config_path, const std::filesystem::path& module_directory)
{
    namespace pl = renderer::polygonal_lighting;
    const auto config = pl::load_render_config(config_path);
    const auto scene_module = pl::module_path(module_directory);
    const auto output_module = renderer::image_processing::output_transform_module_path(module_directory);
    // 線形 EXR では表示用の変換を通さない
    if (!std::filesystem::is_regular_file(scene_module)
        || (config.output.format == renderer::image_export::ImageFileFormat::png
            && !std::filesystem::is_regular_file(output_module)))
        throw std::runtime_error("GPU module file not found; build polygonal_lighting_cli or specify --modules");

    const auto device = renderer::app_support::initialize_cli_device(config.device, module_directory, std::cout);
    pl::SessionOptions options;
    options.extent = config.renderer.extent;
    options.camera = config.camera;
    options.sampling = config.renderer.sampling;
    options.method = config.renderer.method;
    options.ggx_diffuse = config.renderer.ggx_diffuse;
    options.timing = config.renderer.benchmark_frames != 0;
    if (options.timing && config.device.optix_validation)
        throw std::invalid_argument("Disable device.optix_validation for GPU benchmarks");
    options.lights = config.lights;
    options.medium = config.medium;
    options.frame_slots = 1;
    options.optix_validation = config.device.optix_validation;

    const auto comparison = config.renderer.eon_comparison_samples;
    if (comparison)
    {
        options.progressive = true;
        options.sampling.samples_per_light = pl::eon_batch_size(comparison);
    }
    pl::RenderSession session(device, scene_module, renderer::scene_io::build_scene(config.scene), options);
    if (comparison)
    {
        pl::compare_eon(session, config.output.path, comparison,
            options.sampling.samples_per_light, options.sampling.seed);
        return EXIT_SUCCESS;
    }
    benchmark(session, config);
    renderer::app_support::render_cli_image(session, output_module, config.output, std::cout);
    return EXIT_SUCCESS;
}
} // namespace

int RENDERER_CLI_ENTRY_POINT(int argc, std::filesystem::path::value_type** argv)
{
    return renderer::app_support::run_cli(
        argc, argv, "polygonal_lighting_cli", u8"" RENDERER_MODULE_DIRECTORY, render_image);
}