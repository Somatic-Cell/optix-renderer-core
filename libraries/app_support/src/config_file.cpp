#include <renderer/app_support/config_file.hpp>

namespace renderer::app_support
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

} // namespace renderer::app_support