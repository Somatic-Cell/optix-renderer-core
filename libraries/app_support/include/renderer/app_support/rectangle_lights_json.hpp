#pragma once

#include <renderer/emitter/rectangle.hpp>
#include <nlohmann/json_fwd.hpp>

#include <vector>

namespace renderer::app_support
{

struct RectangleLightsCodec
{
    void read(const nlohmann::json& document, std::vector<emitter::RectangleSettings>& lights) const;
    [[nodiscard]] nlohmann::json write(const std::vector<emitter::RectangleSettings>& lights) const;
};

} // namespace renderer::app_support
