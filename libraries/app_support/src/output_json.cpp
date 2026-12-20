#include <renderer/app_support/output_json.hpp>
#include <renderer/config_io/json_fields.hpp>
#include <renderer/config_io/json_path.hpp>

#include <array>
#include <string_view>
#include <utility>

namespace renderer::app_support
{
namespace 
{

using Json = nlohmann::json;

constexpr std::array output_formats{
    std::pair{std::string_view{"png"}, image_export::ImageFileFormat::png},
    std::pair{std::string_view{"exr"}, image_export::ImageFileFormat::exr}
};
constexpr std::array tone_mappings{
    std::pair{std::string_view{"clip"}, image_processing::ToneMapping::clip}
};
constexpr std::array color_encodings{
    std::pair{std::string_view{"srgb"}, image_processing::TransferFunction::srgb}
};

void validate_output_path(const std::filesystem::path& path)
{
    image_export::validate_export_path(path);
    if(path.has_root_name() && !path.has_root_directory())
    {
        throw std::invalid_argument("drive-relative paths are not supported");
    }
}
} // namespace

struct OutputPathCodec
{
    void read(const Json& document, std::filesystem::path& value) const 
    {
        std::filesystem::path candidate;
        config_io::JsonPathCodec{}.read(document, candidate);
        validate_output_path(candidate);
        value = std::move(candidate);
    }

    Json write(const std::filesystem::path& value) const 
    {
        validate_output_path(value);
        return config_io::JsonPathCodec{}.write(value);
    }
};

struct ExposureCodec
{
    void read(const Json& document, image_processing::ExposureEv& value) const 
    {
        if (!document.is_number())
        {
            throw std::invalid_argument("must be a number");
        }
        value = image_processing::ExposureEv{document.get<double>()};
    }

    Json write(image_processing::ExposureEv value) const 
    {
        return value.value();
    }
};


constexpr auto output_fields = [](auto& fields, auto& value)
{
    fields.field("path", value.path, OutputPathCodec{});
    fields.field("format", value.format, config_io::JsonEnumCodec{output_formats});
    fields.field("color_encoding", value.transform.transfer_function, config_io::JsonEnumCodec{color_encodings});
    fields.field("tone_mapping", value.transform.tone_mapping, config_io::JsonEnumCodec{tone_mappings});
    fields.field("exposure_ev", value.transform.exposure_ev, ExposureCodec{});
};

void OutputSettingsCodec::read(
    const nlohmann::json& document, 
    image_export::ExportSettings& value
) const
{
    auto candidate = value;
    config_io::read_json_fields_in_place(document, candidate, output_fields);

    // 部分読み込みでは，省略されたフィールドの元の値も検査してから反映する
    image_export::validate_export_settings(candidate);
    value = std::move(candidate);
}

nlohmann::json OutputSettingsCodec::write(
    const image_export::ExportSettings& value
) const
{
    return config_io::write_json_fields(value, output_fields);
}

} // namespace renderer::app_support