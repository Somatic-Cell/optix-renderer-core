#include <renderer/app_support/camera_json.hpp>
#include <renderer/config_io/json_fields.hpp>

#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace renderer::app_support
{

namespace 
{
using Json = nlohmann::json;

constexpr auto pose_fields = [](auto& fields, auto& value)
{
    fields.field("position",    value.position,     config_io::JsonVector3Codec{});
    fields.field("target",      value.target,       config_io::JsonVector3Codec{});
    fields.field("up",          value.up,           config_io::JsonVector3Codec{});
};

struct PoseCodec
{
    void read(const Json& document, camera::Pose& value) const
    {
        config_io::read_json_fields_in_place(document, value, pose_fields);
    }

    [[nodiscard]] Json write(const camera::Pose& value) const
    {
        return config_io::write_json_fields(value, pose_fields);
    }
};

struct ProjectionCodec
{
    void read(const Json& document, camera::Projection& value) const
    {
        config_io::JsonObjectReader reader(document);
        std::string type = std::holds_alternative<camera::Pinhole>(value)
            ? "pinhole" : "orthographic";
        reader.field("type", type);

        if(type == "pinhole")
        {
            if(!std::holds_alternative<camera::Pinhole>(value)) value = camera::Pinhole{};
            reader.field("vertical_fov_degrees", std::get<camera::Pinhole>(value).vertical_fov_degrees);
        }
        else if(type == "orthographic")
        {
            if(!std::holds_alternative<camera::Orthographic>(value)) value = camera::Orthographic{};
            reader.field("vertical_extent", std::get<camera::Orthographic>(value).vertical_extent);
        }
        else 
        {
            throw std::invalid_argument("type: unsupported value '" + type + "'");
        }
        reader.finish();
    }

    [[nodiscard]] Json write(const camera::Projection& value) const
    {
        config_io::JsonObjectWriter writer;
        std::visit([&](const auto&projection)
        {
            using Model = std::remove_cvref_t<decltype(projection)>;
            if constexpr (std::is_same_v<Model, camera::Pinhole>)
            {
                writer.field("type", std::string{"pinhole"});
                writer.field("vertical_fov_degrees", projection.vertical_fov_degrees);    
            }
            else
            {
                writer.field("type", std::string{"orthographic"});
                writer.field("vertical_extent", projection.vertical_extent);    
            }
            
        }, value);
        return writer.take();
    }
};

constexpr auto camera_fields = [](auto& fields, auto& value)
{
    fields.field("pose", value.pose, PoseCodec{});
    fields.field("projection", value.projection, ProjectionCodec{});
};

} // namespace 

void CameraSettingsCodec::read(const nlohmann::json& document, camera::Settings& value) const
{
    // schema_version 1 の既存ファイルも読めるよう，旧名は入力時だけ受け付ける
    // 両方を指定した場合は，どちらかを暗黙に優先せずエラーにする
    if (document.contains("model"))
    {
        if (document.contains("projection"))
            throw std::invalid_argument("specify only 'projection'; 'model' is its legacy name");
        auto candidate = value;
        config_io::JsonObjectReader reader(document);
        reader.field("pose", candidate.pose, PoseCodec{});
        reader.field("model", candidate.projection, ProjectionCodec{});
        reader.finish();
        value = std::move(candidate);
        return;
    }
    config_io::read_json_fields(document, value, camera_fields);
}

nlohmann::json CameraSettingsCodec::write(const camera::Settings& value) const
{
    return config_io::write_json_fields(value, camera_fields);
}

} // namespace renderer::app_support