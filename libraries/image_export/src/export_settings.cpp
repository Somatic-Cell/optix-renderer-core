#include <renderer/image_export/export_settings.hpp>
#include <renderer/image_io/png_writer.hpp>
#include <renderer/image_io/exr_writer.hpp>
#include <stdexcept>

namespace renderer::image_export
{

namespace 
{
} // namespace

void validate_export_path(const std::filesystem::path& path)
{
    if(path.empty())
    {
        throw std::invalid_argument("Export path must not be empty");
    }

    if(
        path.native().find(std::filesystem::path::value_type{})
        != std::filesystem::path::string_type::npos
    ){
        throw std::invalid_argument("Export path must not contain NUL");
    }

}

void validate_export_settings(const ExportSettings& settings)
{
    validate_export_path(settings.path);
    if (settings.format != ImageFileFormat::png && settings.format != ImageFileFormat::exr)
        throw std::invalid_argument("Unsupported image file format");
    image_processing::validate_output_transform_settings(settings.transform);
}

void validate_export_dimensions(ImageFileFormat format, std::uint32_t width, std::uint32_t height)
{
    switch (format)
    {
        case ImageFileFormat::png: image_io::validate_png_dimensions(width, height); return;
        case ImageFileFormat::exr: image_io::validate_exr_dimensions(width, height); return;
    }
    throw std::invalid_argument("Unsupported image file format");
}

void validate_export_request(
    const ExportSettings& settings,
    std::uint32_t width,
    std::uint32_t height
)
{
    validate_export_settings(settings);
    validate_export_dimensions(settings.format, width, height);
}

void write_export_image(
    const ExportSettings& settings,
    HostRGB8ImageView image
)
{
    validate_export_request(settings, image.width, image.height);
    if (settings.format != ImageFileFormat::png)
        throw std::invalid_argument("RGB8 export requires PNG format");
    image_io::write_png(settings.path, image);
}

void write_export_image(const ExportSettings& settings, HostRGB32fImageView image)
{
    validate_export_request(settings, image.width, image.height);
    if (settings.format != ImageFileFormat::exr)
        throw std::invalid_argument("RGB32f export requires EXR format");
    image_io::write_exr(settings.path, image);
}

} // namespace renderer::image_export
