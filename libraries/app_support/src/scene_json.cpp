#include <renderer/app_support/scene_json.hpp>
#include <renderer/config_io/json_fields.hpp>
#include <renderer/config_io/json_path.hpp>

#include <stdexcept>
#include <utility>

namespace renderer::app_support
{
namespace
{

constexpr auto scene_fields = [](auto& fields, auto& value)
{
    fields.optional_field("model_path", value.model_path, config_io::JsonPathCodec{});
};

void validate_scene(const SceneSettings& scene)
{
    if (!scene.model_path) return;
    const auto& path = *scene.model_path;
    if (path.empty() || path.native().find(std::filesystem::path::value_type{}) != path.native().npos)
        throw std::invalid_argument("model_path: expected a nonempty file path without a null character");
    if (path.has_root_name() && !path.has_root_directory())
        throw std::invalid_argument("model_path: drive-relative paths are not supported");
}

} // namespace

void from_json(const nlohmann::json& document, SceneSettings& value)
{
    SceneSettings candidate;
    config_io::read_json_fields_in_place(document, candidate, scene_fields);
    validate_scene(candidate);
    value = std::move(candidate);
}

void to_json(nlohmann::json& document, const SceneSettings& value)
{
    validate_scene(value);
    document = config_io::write_json_fields(value, scene_fields);
}

} // namespace renderer::app_support
