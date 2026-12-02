#include <renderer/camera/settings.hpp>

#include <cuda_render_math/vector_geometry.hpp>
#include <cuda_render_math/vector_math.hpp>

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace renderer::camera
{
namespace
{

// 正の有限値であるかどうかをチェック
float checked_half_extent(
    double value,       
    const char* message // エラー時に送出すメッセージ
) 
{
    if (!std::isfinite(value) || value > (std::numeric_limits<float>::max)())
    {
        throw std::invalid_argument(message);
    }

    const auto result = static_cast<float>(value);
    if (result <= 0.0f)
    {
        throw std::invalid_argument(message);
    }

    return result;
}
} // namespace 

Camera prepare_camera(
    const Settings& settings,
    ImageExtent extent
)
{
    namespace math = cuda_render_math;

    if (!math::is_all_finite(settings.pose.position))
    {
        throw std::invalid_argument("Camera pose.position must be finite");
    }
    if (!math::is_all_finite(settings.pose.target))
    {
        throw std::invalid_argument("Camera pose.target must be finite");
    }
    if (!math::is_all_finite(settings.pose.up))
    {
        throw std::invalid_argument("Camera pose.up must be finite");
    }

    const auto position = math::vector_cast<double>(settings.pose.position);
    const auto view = math::vector_cast<double>(settings.pose.target) - position;
    const auto up_hint = math::vector_cast<double>(settings.pose.position);

    math::vec3d forward;
    if(!math::try_normalize(view, forward))
    {
        throw std::invalid_argument("Camera pose.target must differ from pose.position");
    }

    math::vec3d right;
    if(!math::try_normalize(math::cross(view, up_hint), right))
    {
        throw std::invalid_argument("Camera pose.up must be nonzero and nonparallel to the view direction");
    }

    const auto up = math::normalize(math::cross(right, forward));

    Camera camera;
    camera.position = settings.pose.position;
    camera.right    = math::vector_cast<float>(right);
    camera.up       = math::vector_cast<float>(up);
    camera.forward  = math::vector_cast<float>(forward);

    double half_height;
    if(const auto* orthographic = std::get_if<Orthographic>(&settings.projection))
    {
        if(!std::isfinite(orthographic->vertical_extent) || orthographic->vertical_extent <= 0.0f)
        {
            throw std::invalid_argument("Camera orthographic.vertical_extent must be finite and positive");
        }
        half_height = static_cast<double>(orthographic->vertical_extent) * 0.5;
        camera.projection = ProjectionKind::orthographic;
    } 
    else
    {
        const auto& pinhole = std::get<Pinhole>(settings.projection);
        const double fov = pinhole.vertical_fov_degrees;

        if(!(fov > 0.0 && fov < 180.0))
        {
            throw std::invalid_argument("Camera pinhole.vertical_fov_degrees must be in (0, 180)");
        }
        half_height = std::tan(fov * std::numbers::pi / 360);
        camera.projection = ProjectionKind::pinhole;
    }

    const double aspect = static_cast<double>(extent.width) / extent.height;
    camera.half_height  = checked_half_extent(half_height, "Camera vertical projection extent mus be representable as a positive finite float");
    camera.half_width   = checked_half_extent(half_height * aspect, "Camera horizontal projection extent mus be representable as a positive finite float");

    if(camera.projection == ProjectionKind::orthographic)
    {
        const auto origin_bound = math::abs(camera.position) + 
            (math::abs(camera.right) * camera.half_width + math::abs(camera.up) * camera.half_height);
        
        if(!math::is_all_finite(origin_bound))
        {
            throw std::invalid_argument("Camera orthographic ray origin exceed the float range");
        }
    }

    return camera;

}
} // namespace renderer::camera