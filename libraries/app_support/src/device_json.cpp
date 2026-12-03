#include <renderer/app_support/device_json.hpp>
#include <renderer/config_io/json_fields.hpp>

#include <stdexcept>

namespace renderer::app_support
{
namespace 
{

constexpr auto device_fields = [](auto& fields, auto& value)
{
    fields.field("ordinal", value.ordinal);
    fields.field("optix_validation", value.optix_validation);
};

void validate_device(const DeviceSettings& value)
{
    // GPU を絶対に使う想定なので，負の番号は受け付けない
    if(value.ordinal < 0)
    {
        throw std::invalid_argument("ordinal must not be negative");
    }
}

} // namespace

void from_json(const nlohmann::json& document, DeviceSettings& value)
{
    auto candidate = value;
    config_io::read_json_fields_in_place(document, candidate, device_fields);
    validate_device(candidate);
    value = candidate;
}

void to_json(nlohmann::json& document, const DeviceSettings& value)
{
    validate_device(value);
    document = config_io::write_json_fields(value, device_fields);
}

} // namespace renderer::app_support
