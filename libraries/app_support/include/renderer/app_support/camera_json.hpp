#pragma once 

#include <renderer/camera/settings.hpp>
#include <nlohmann/json_fwd.hpp>

namespace renderer::app_support
{

struct CameraSettingsCodec
{
    void read(const nlohmann::json& document, camera::Settings& value) const;
    [[nodiscard]] nlohmann::json write(const camera::Settings& value) const;
};

} // namespace renderer::app_support
