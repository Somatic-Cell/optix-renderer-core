#include <renderer/config_io/json_path.hpp>
#include <renderer/config_io/json_fields.hpp>

namespace renderer::config_io
{

std::filesystem::path absolute_config_path(const std::filesystem::path& path)
{
    if (path.empty())
    {
        throw std::invalid_argument("Configuration path must not be empty");
    }
    return std::filesystem::absolute(path).lexically_normal();
}

std::filesystem::path resolve_config_path(
    const std::filesystem::path& config_directory,
    const std::filesystem::path& path)
{
    return (config_directory / path).lexically_normal();
}

std::filesystem::path relative_config_path(
    const std::filesystem::path& config_directory,
    const std::filesystem::path& path)
{
    const auto absolute = std::filesystem::absolute(path).lexically_normal();
    const auto relative = absolute.lexically_relative(config_directory);
    // ドライブが異なる場合は相対化できないので，絶対パスを保存する
    return relative.empty() ? absolute : relative;
}

std::string path_to_utf8(const std::filesystem::path& path)
{
    const auto text = path.generic_u8string();
    return std::string(text.begin(), text.end());
}

void JsonPathCodec::read(
    const nlohmann::json& document,
    std::filesystem::path & value
) const 
{
    std::string text;
    JsonValueCodec{}.read(document, text);
    value = std::filesystem::path(std::u8string(text.begin(), text.end()));
}

nlohmann::json JsonPathCodec::write(const std::filesystem::path& value) const
{
    return path_to_utf8(value);
}

} // namespace renderer::config_io