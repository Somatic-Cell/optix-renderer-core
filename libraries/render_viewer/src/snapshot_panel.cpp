#include "snapshot_panel.hpp"

#include <renderer/render_viewer/viewer.hpp>
#include <imgui.h>

#include <chrono>
#include <ctime>
#include <stdexcept>
#include <string>
#include <string_view>

namespace renderer::render_viewer
{
namespace
{
std::filesystem::path utf8_path(std::string_view text)
{
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

std::filesystem::path automatic_name(const char* extension)
{
    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm local{};
#if defined(_WIN32)
    if (::localtime_s(&local, &now) != 0)
#else
    if (!::localtime_r(&now, &local))
#endif
        throw std::runtime_error("Cannot obtain local time for snapshot name");
    char name[64];
    if (std::strftime(name, sizeof(name), "snapshot_%Y-%m-%d_%H%M%S", &local) == 0)
        throw std::runtime_error("Cannot format snapshot name");
    return std::string(name) + extension;
}
} // namespace

std::optional<std::filesystem::path> SnapshotPanel::draw(bool can_save)
{
    if(open_requested_)
    {
        ImGui::OpenPopup("Save snapshot...");
        open_requested_ = false;    
    }

    if(!ImGui::BeginPopupModal("Save snapshot...", nullptr, ImGuiWindowFlags_AlwaysAutoResize))
    {
        return std::nullopt;
    }

    ImGui::InputText("Folder", folder_, sizeof(folder_));
    ImGui::InputTextWithHint("Filename", "Automatic if empty", filename_, sizeof(filename_));
    const char* formats[] = {"PNG (display)", "EXR (linear RGB32F)"};
    ImGui::Combo("Format", &format_, formats, 2);
    ImGui::BeginDisabled(!can_save);
    const bool clicked = ImGui::Button("Save");
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool cancelled = ImGui::Button("Cancel");
    if(clicked || cancelled) ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
    if (!clicked) return std::nullopt;

    if (folder_[0] == '\0') throw std::invalid_argument("Enter an output folder");
    const char* extension = format_ == 0 ? ".png" : ".exr";
    auto name = filename_[0] == '\0' ? automatic_name(extension) : utf8_path(filename_);
    if (name.has_parent_path() || name.has_root_path() || name == "." || name == "..")
        throw std::invalid_argument("Use the Folder field for the directory");
    if (name.extension().empty()) name += extension;
    auto suffix = name.extension().u8string();
    for (auto& c : suffix)
        if (c >= u8'A' && c <= u8'Z') c = static_cast<char8_t>(c + (u8'a' - u8'A'));
    const auto expected = format_ == 0 ? u8".png" : u8".exr";
    if (suffix != expected) throw std::invalid_argument("Filename extension does not match the selected format");
    return utf8_path(folder_) / name;
}
} // namespace renderer::render_viewer

