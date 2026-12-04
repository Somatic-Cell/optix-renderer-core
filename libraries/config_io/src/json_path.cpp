#include <renderer/config_io/json_path.hpp>
#include <renderer/config_io/json_fields.hpp>

namespace renderer::config_io
{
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