#pragma once 

#include <renderer/config_io/json_document.hpp>
#include <renderer/config_io/json_fields.hpp>
#include <renderer/config_io/json_path.hpp>

#include <filesystem>
#include <stdexcept>
#include <string>

namespace renderer::app_support
{

using config_io::bind_schema_version;
using config_io::absolute_config_path;
using config_io::relative_config_path;
using config_io::resolve_config_path;

// Config は Json に変換可能
template<class Config>
[[nodiscard]] Config load_config_file(const std::filesystem::path& path)
{
    const auto document = config_io::load_json_document(path);
    try
    {
        return document.get<Config>();
    }
    catch(const std::invalid_argument& error)
    {
        throw std::invalid_argument(
            "Configuration '" + config_io::path_to_utf8(path) + "': " + error.what()
        );
    }
}

} // namespace renderer::app_support