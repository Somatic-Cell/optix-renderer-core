#pragma once

#include <renderer/app_support/device_settings.hpp>
#include <nlohmann/json_fwd.hpp>

namespace renderer::app_support
{

void from_json(
    const nlohmann::json& document, 
    DeviceSettings& value
);

void to_json(
    nlohmann::json& document, 
    const DeviceSettings& value
);

} // namespace renderer::app_support
