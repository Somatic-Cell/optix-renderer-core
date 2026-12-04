#pragma once

#include <nlohmann/json_fwd.hpp>

#include <filesystem>
#include <optional>

namespace renderer::app_support
{

struct SceneSettings
{
    std::optional<std::filesystem::path> model_path;
};

void from_json(const nlohmann::json& document, SceneSettings& value);
void to_json(nlohmann::json& document, const SceneSettings& value);

} // namespace renderer::app_support
