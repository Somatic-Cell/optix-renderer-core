#include "camera_panel.hpp"

#include <cuda_render_math/vector_geometry.hpp>
#include <imgui.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <variant>

namespace renderer::render_viewer
{
namespace
{
namespace math = cuda_render_math;

bool edit_vector(const char* label, math::vec3f& value)
{
    // ImGui は配列を要求するため，独立した x/y/z メンバへのポインタ演算を避ける
    float elements[]{value.x, value.y, value.z};
    ImGui::TextUnformatted(label);
    ImGui::SetNextItemWidth(-FLT_MIN);
    ImGui::PushID(label);
    const bool edited = ImGui::InputFloat3("##value", elements, "%.6g");
    ImGui::PopID();
    if (!edited) return false;
    value = {elements[0], elements[1], elements[2]};
    return true;
}

math::vec3d rotate(math::vec3d value, math::vec3d unit_axis, double angle)
{
    // 単位軸まわりの Rodrigues の回転式．
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    return value * cosine + math::cross(unit_axis, value) * sine
        + unit_axis * (math::dot(unit_axis, value) * (1.0 - cosine));
}
} // namespace

CameraPanel::CameraPanel(const camera::Settings& initial, ImageExtent extent)
    : initial_(initial), extent_(extent)
{
    set_settings(initial);
}

void CameraPanel::set_settings(const camera::Settings& settings)
{
    const auto prepared = camera::prepare_camera(settings, extent_);
    settings_ = settings;
    draft_ = settings;
    prepared_ = prepared;
    if(const auto* pinhole = std::get_if<camera::Pinhole>(&settings.projection))
    {
        pinhole_ = *pinhole;
    }
    else
    {
        orthographic_ = std::get<camera::Orthographic>(settings.projection);
    }
    error_.clear();
}

bool CameraPanel::select_projection(camera::ProjectionKind projection)
{
    if (projection == camera::ProjectionKind::pinhole) draft_.projection = pinhole_;
    else draft_.projection = orthographic_;
    return accept_edit(draft_);
}

void CameraPanel::reset()
{
    pinhole_ = {};
    orthographic_ = {};
    set_settings(initial_);
}

bool CameraPanel::accept_edit(const camera::Settings& settings)
{
    try
    {
        set_settings(settings);
        return true;
    }
    catch (const std::invalid_argument& error)
    {
        error_ = error.what();
        return false;
    }
}

bool CameraPanel::draw()
{
    if (!ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) return false;

    bool edited = edit_vector("Position", draft_.pose.position);
    edited |= edit_vector("Target", draft_.pose.target);
    edited |= edit_vector("Up", draft_.pose.up);

    bool accepted = false;
    int model = std::holds_alternative<camera::Pinhole>(draft_.projection) ? 0 : 1;
    ImGui::TextUnformatted("Projection");
    ImGui::SetNextItemWidth(-FLT_MIN);
    if (ImGui::Combo("##projection", &model, "Pinhole\0Orthographic\0"))
    {
        accepted = select_projection(model == 0
            ? camera::ProjectionKind::pinhole : camera::ProjectionKind::orthographic);
        edited = false;
    }
    if (auto* pinhole = std::get_if<camera::Pinhole>(&draft_.projection))
    {
        ImGui::TextUnformatted("Vertical FOV (degrees)");
        ImGui::SetNextItemWidth(-FLT_MIN);
        edited |= ImGui::InputFloat("##vertical_fov", &pinhole->vertical_fov_degrees, 1.0f, 10.0f, "%.6g");
    }
    else
    {
        ImGui::TextUnformatted("Vertical extent (scene units)");
        ImGui::SetNextItemWidth(-FLT_MIN);
        edited |= ImGui::InputFloat("##vertical_extent", &std::get<camera::Orthographic>(draft_.projection).vertical_extent,
            0.1f, 1.0f, "%.6g");
    }

    if (edited) accepted = accept_edit(draft_) || accepted;
    if (ImGui::Button("Reset to initial camera"))
    {
        reset();
        accepted = true;
    }
    if (ImGui::IsItemHovered())
        ImGui::SetTooltip("Restore the camera pose and projection loaded at startup.");
    ImGui::TextWrapped("Drag: orbit. Shift-drag or middle-drag: pan. Wheel: dolly / orthographic zoom.");
    if (!error_.empty()) ImGui::TextWrapped("Camera input: %s", error_.c_str());
    return accepted;
}

bool CameraPanel::navigate(const CameraMotion& motion)
{
    if (motion.orbit_x == 0.0f && motion.orbit_y == 0.0f
        && motion.pan_x == 0.0f && motion.pan_y == 0.0f && motion.zoom == 0.0f) return false;

    // マウス操作は，数値欄に無効な入力が残っていても最後の有効な姿勢から始める．
    auto candidate = settings_;
    auto position = math::vector_cast<double>(settings_.pose.position);
    auto target = math::vector_cast<double>(settings_.pose.target);
    const auto offset = position - target;
    const double distance = math::length(offset);

    if (motion.orbit_x != 0.0f || motion.orbit_y != 0.0f)
    {
        // up を回転の鉛直軸とする．既定の up はワールドの +Y．
        const auto up = math::normalize(math::vector_cast<double>(settings_.pose.up));
        const double yaw = -static_cast<double>(motion.orbit_x) * std::numbers::pi;
        const auto right = rotate(math::vector_cast<double>(prepared_.right), up, yaw);
        const double elevation = std::asin(std::clamp(math::dot(offset / distance, up), -1.0, 1.0));
        // 操作中に視線と up が平行にならないよう，極の直前で止める．
        constexpr double pole = std::numbers::pi / 2.0 - 0.001;
        const double next_elevation = std::clamp(
            elevation + static_cast<double>(motion.orbit_y) * std::numbers::pi, -pole, pole);
        position = target + rotate(rotate(offset, up, yaw), right, elevation - next_elevation);
    }

    if (motion.pan_x != 0.0f || motion.pan_y != 0.0f)
    {
        const double half_height = prepared_.half_height
            * (prepared_.projection == camera::ProjectionKind::pinhole ? distance : 1.0);
        const auto translation = (math::vector_cast<double>(prepared_.right) * -static_cast<double>(motion.pan_x)
            + math::vector_cast<double>(prepared_.up) * static_cast<double>(motion.pan_y)) * (2.0 * half_height);
        position += translation;
        target += translation;
    }

    if (motion.zoom != 0.0f)
    {
        const double factor = std::exp(-static_cast<double>(motion.zoom) * 0.1);
        if (auto* orthographic = std::get_if<camera::Orthographic>(&candidate.projection))
        {
            orthographic->vertical_extent = static_cast<float>(orthographic->vertical_extent * factor);
        }
        else
        {
            position = target + (position - target) * factor;
        }
    }

    candidate.pose.position = math::vector_cast<float>(position);
    candidate.pose.target = math::vector_cast<float>(target);
    return accept_edit(candidate);
}

} // namespace renderer::render_viewer
