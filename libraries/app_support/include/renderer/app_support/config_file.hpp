#pragma once 

#include <renderer/config_io/json_document.hpp>
#include <renderer/config_io/json_path.hpp>

#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace renderer::app_support
{

// 読み込み時にバージョンをたしかめる
// 書き込み時には対応しているバージョンを出力する
template<class Fields>
void bind_schema_version(Fields& fields)
{
    // TODO: バージョンが直書き
    constexpr std::uint32_t supported_version = 1;
    auto version = supported_version;
    fields.required("schema_version", version);
    if(version != supported_version)
    {
        throw std::invalid_argument("schema version: unsupported schema version; expected " + std::to_string(supported_version));
    }
}

[[nodiscard]] std::filesystem::path absolute_config_path(const std::filesystem::path& path);

[[nodiscard]] std::filesystem::path resolve_config_path(
    const std::filesystem::path& config_directory,
    const std::filesystem::path& path
);
[[nodiscard]] std::filesystem::path relative_config_path(
    const std::filesystem::path& config_directory,
    const std::filesystem::path& path
);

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