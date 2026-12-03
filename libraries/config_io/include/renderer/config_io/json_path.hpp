#pragma once 

#include <nlohmann/json_fwd.hpp>

#include <filesystem>
#include <string>

namespace renderer::config_io
{

// JSON と診断メッセージの通知に使う UTF-8 のパス表現
[[nodiscard]] std::string path_to_utf8(const std::filesystem::path& path);

struct JsonPathCodec
{
    void read(const nlohmann::json& document, std::filesystem::path& value) const;
    [[nodiscard]] nlohmann::json write(const std::filesystem::path& value) const;
};

} // namespace renderer::config_io