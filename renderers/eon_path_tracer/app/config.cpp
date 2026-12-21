#include "config.hpp"
#include <renderer/app_support/camera_json.hpp>
#include <renderer/app_support/config_file.hpp>
#include <renderer/app_support/device_json.hpp>
#include <renderer/app_support/output_json.hpp>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace renderer::eon_path_tracer
{
namespace
{
constexpr std::array<std::pair<std::string_view, Integrator>, 2> integrators{{
    {"pt", Integrator::pt}, {"nee_mis", Integrator::nee_mis}
}};

constexpr auto renderer_fields = [](auto& f, Config& c)
{
    std::string type;
    f.required("type", type);
    if (type != "eon_path_tracer") throw std::invalid_argument("Expected eon_path_tracer");
    f.required("width", c.extent.width);
    f.required("height", c.extent.height);
    f.field("spp", c.spp);
    f.optional_field("target_gpu_ms", c.target_gpu_ms);
    f.field("max_bounces", c.max_bounces);
    f.field("seed", c.seed);
    f.optional_field("sampler", c.sampler, config_io::JsonEnumCodec{samplers});
    f.optional_field("integrator", c.integrator, config_io::JsonEnumCodec{integrators});
};

constexpr auto light_fields = [](auto& f, emitter::RectangleSettings& light)
{
    f.required("center", light.center, config_io::JsonVector3Codec{});
    f.required("half_u", light.half_u, config_io::JsonVector3Codec{});
    f.required("half_v", light.half_v, config_io::JsonVector3Codec{});
    f.required("radiance", light.color, config_io::JsonVector3Codec{});
};

constexpr auto region_fields = [](auto& f, Region& r)
{
    f.required("x", r.x);
    f.required("y", r.y);
    f.required("width", r.width);
    f.required("height", r.height);
};
} // namespace

void from_json(const nlohmann::json& document, Config& config)
{
    config_io::read_json_fields_in_place(document, config, [](auto& f, Config& c)
    {
        app_support::bind_schema_version(f);
        f.field("device", c.device);
        f.required("renderer", c, config_io::JsonObjectCodec{renderer_fields});
        f.required("scene", c.scene);
        f.required("light", c.light, config_io::JsonObjectCodec{light_fields});
        f.required("camera", c.camera, app_support::CameraSettingsCodec{});
        f.optional_field("roi", c.roi, config_io::JsonObjectCodec{region_fields});
        f.required("output", c.output, app_support::OutputSettingsCodec{});
    });
    if (!config.spp || !config.max_bounces)
        throw std::invalid_argument("spp and max_bounces must be positive");
    if (config.target_gpu_ms == 0)
        throw std::invalid_argument("target_gpu_ms must be positive");
    if (config.output.format != image_export::ImageFileFormat::exr)
        throw std::invalid_argument("Use linear EXR output for EON comparisons");
    const auto [w, h] = config.extent;
    image_export::validate_export_dimensions(config.output.format, w, h);
    if (config.roi)
    {
        const auto [x, y, width, height] = *config.roi;
        if (!width || !height || x >= w || y >= h || width > w - x || height > h - y)
            throw std::invalid_argument("roi must lie inside the image");
    }
}

Config load_config(const std::filesystem::path& path)
{
    const auto file = app_support::absolute_config_path(path);
    auto c = app_support::load_config_file<Config>(file);
    scene_io::resolve_model_paths(c.scene, file.parent_path());
    c.output.path = app_support::resolve_config_path(file.parent_path(), c.output.path);
    return c;
}
} // namespace renderer::eon_path_tracer
