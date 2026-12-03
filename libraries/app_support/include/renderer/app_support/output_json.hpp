#pragma once

#include <renderer/image_export/export_settings.hpp>
#include <nlohmann/json_fwd.hpp>

namespace renderer::app_support
{

struct OutputSettingsCodec
{
    void read(const nlohmann::json& document, image_export::ExportSettings& value) const;
    [[nodiscard]] nlohmann::json write(const image_export::ExportSettings& value) const;
};

} // namespace renderer::app_support
