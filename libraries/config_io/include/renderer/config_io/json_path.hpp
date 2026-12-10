#pragma once 

#include <nlohmann/json_fwd.hpp>

#include <filesystem>
#include <string>

namespace renderer::config_io
{

[[nodiscard]] std::filesystem::path absolute_config_path(const std::filesystem::path& path);

[[nodiscard]] std::filesystem::path resolve_config_path(
    const std::filesystem::path& config_directory,
    const std::filesystem::path& path
);
[[nodiscard]] std::filesystem::path relative_config_path(
    const std::filesystem::path& config_directory,
    const std::filesystem::path& path
);

// JSON と診断メッセージの通知に使う UTF-8 のパス表現
[[nodiscard]] std::string path_to_utf8(const std::filesystem::path& path);


struct JsonPathCodec
{
    void read(const nlohmann::json& document, std::filesystem::path& value) const;
    [[nodiscard]] nlohmann::json write(const std::filesystem::path& value) const;
};

} // namespace renderer::config_io