#pragma once

#include <renderer/scene/scene.hpp>
#include <renderer/scene_io/scene_settings.hpp>

namespace renderer::scene_io
{

[[nodiscard]] scene::Scene build_scene(const SceneSettings& settings);

} // namespace renderer::scene_io
