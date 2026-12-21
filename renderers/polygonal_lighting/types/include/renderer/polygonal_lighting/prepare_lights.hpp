#pragma once

#include <renderer/polygonal_lighting/light_settings.hpp>
#include <renderer/polygonal_lighting/polygon_lights.hpp>
#include <span>

namespace renderer::polygonal_lighting
{
// 空なら D1 の発光メッシュを使う
[[nodiscard]] PolygonLights prepare_lights(std::span<const LightSettings> settings);
} // namespace renderer::polygonal_lighting
