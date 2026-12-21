#pragma once

#include "sampling.hpp"
#include <renderer/app_support/device_settings.hpp>
#include <renderer/camera/settings.hpp>
#include <renderer/image_export/export_settings.hpp>
#include <renderer/scene_io/scene_settings.hpp>
#include <cstdint>
#include <filesystem>
#include <optional>

namespace renderer::eon_path_tracer
{
struct Region
{
    unsigned x{}, y{}, width{}, height{};
};

struct Config
{
    app_support::DeviceSettings device;
    ImageExtent extent{};
    unsigned spp = 50;
    unsigned max_bounces = 50;
    std::uint64_t seed = 1;
    std::optional<Sampler> sampler;
    std::optional<Integrator> integrator;
    std::optional<Region> roi;
    camera::Settings camera;
    scene_io::SceneSettings scene;
    emitter::RectangleSettings light;
    image_export::ExportSettings output;
};

[[nodiscard]] Config load_config(const std::filesystem::path& path);
int run(const std::filesystem::path& path, const std::filesystem::path& modules);
} // namespace renderer::eon_path_tracer
