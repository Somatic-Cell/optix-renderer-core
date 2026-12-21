#pragma once

#include "sampling.hpp"
#include <renderer/app_support/device_settings.hpp>
#include <renderer/camera/settings.hpp>
#include <renderer/image_export/export_settings.hpp>
#include <renderer/scene_io/scene_settings.hpp>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string_view>
#include <utility>

namespace renderer::eon_path_tracer
{
// ホスト側の実行条件．all だけは複数の raygen を順番に実行する．
enum class Sampler { cosine, cltc_uniform, atc5_t0_safe, all };
inline constexpr std::array<std::pair<std::string_view, Sampler>, 4> samplers{{
    {"cosine", Sampler::cosine}, {"cltc_uniform", Sampler::cltc_uniform},
    {"atc5_t0_safe", Sampler::atc5_t0_safe}, {"all", Sampler::all}
}};

struct Region
{
    unsigned x{}, y{}, width{}, height{};
};

struct Config
{
    app_support::DeviceSettings device;
    ImageExtent extent{};
    unsigned spp = 50;
    bool write_variance = false;
    std::optional<unsigned> target_gpu_ms;
    unsigned max_bounces = 50;
    std::uint64_t seed = 1;
    std::optional<Sampler> sampler;
    std::optional<Integrator> integrator;
    std::optional<Region> roi;
    camera::Settings camera;
    scene_io::SceneSettings scene;
    std::optional<emitter::RectangleSettings> light;
    std::optional<Environment> environment;
    image_export::ExportSettings output;
};

[[nodiscard]] Config load_config(const std::filesystem::path& path);
int run(const std::filesystem::path& path, const std::filesystem::path& modules);
} // namespace renderer::eon_path_tracer
