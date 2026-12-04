#include <renderer/app_support/rectangle_lights_json.hpp>
#include <renderer/config_io/json_fields.hpp>

#include <stdexcept>
#include <string>
#include <utility>

namespace renderer::app_support
{
namespace
{

constexpr auto rectangle_fields = [](auto& fields, auto& light)
{
    std::string type = "rectangle";
    fields.field("type", type);
    if (type != "rectangle")
        throw std::invalid_argument("type: unsupported light '" + type + "'");

    const config_io::JsonVector3Codec vector;
    fields.required("center", light.center, vector);
    fields.required("half_u", light.half_u, vector);
    fields.required("half_v", light.half_v, vector);
    fields.field("color", light.color, vector);
    fields.field("radiance_scale", light.radiance_scale);
    fields.field("enabled", light.enabled);
};

} // namespace

void RectangleLightsCodec::read(const nlohmann::json& document,
    std::vector<emitter::RectangleSettings>& lights) const
{
    if (!document.is_array()) throw std::invalid_argument("must be an array");
    std::vector<emitter::RectangleSettings> result;
    result.reserve(document.size());
    for (const auto& item : document)
    {
        emitter::RectangleSettings light{};
        try
        {
            config_io::read_json_fields_in_place(item, light, rectangle_fields);
        }
        catch (const std::invalid_argument& error)
        {
            throw std::invalid_argument("[" + std::to_string(result.size()) + "]: " + error.what());
        }
        result.push_back(light);
    }
    lights = std::move(result);
}

nlohmann::json RectangleLightsCodec::write(const std::vector<emitter::RectangleSettings>& lights) const
{
    auto result = nlohmann::json::array();
    for (const auto& light : lights)
        result.push_back(config_io::write_json_fields(light, rectangle_fields));
    return result;
}

} // namespace renderer::app_support
