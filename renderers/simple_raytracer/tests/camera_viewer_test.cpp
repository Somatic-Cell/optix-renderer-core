#include <renderer/simple_raytracer/viewer_application.hpp>
#include <renderer/render_viewer/viewer.hpp>

#include <GLFW/glfw3.h>
#include <imgui.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef RENDERER_MODULE_DIRECTORY
#error RENDERER_MODULE_DIRECTORY must point to staged GPU modules
#endif

namespace
{
namespace rv = renderer::render_viewer;
using Clock = std::chrono::steady_clock;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void wait_for_image(rv::Viewer& viewer, std::uint64_t count)
{
    const auto started = Clock::now();
    for (;;)
    {
        const auto previous_ui_frame = ImGui::GetFrameCount();
        require(viewer.update(), "Viewer closed before presenting the requested camera");
        const auto status = viewer.status();
        if (status.error) std::rethrow_exception(status.error);
        const auto statistics = viewer.statistics();
        require(statistics.received_images <= count && statistics.display_updates <= count,
            "Camera updates produced extra frames");
        if (status.phase == rv::ViewerPhase::idle
            && statistics.received_images == count && statistics.display_updates == count
            && ImGui::GetFrameCount() != previous_ui_frame) return;
        require(Clock::now() - started < std::chrono::seconds(120), "Camera viewer update timed out");
    }
}

std::array<std::uint8_t, 4> displayed_center()
{
    // 実際の ImGui 描画コマンドから画像を特定し，表示面を観測する．
    const auto* data = ImGui::GetDrawData();
    require(data && data->Valid, "Missing viewer draw data");
    const auto atlas = ImGui::GetIO().Fonts->TexRef.GetTexID();
    ImTextureID image = ImTextureID_Invalid;
    for (const auto* list : data->CmdLists)
    {
        for (const auto& command : list->CmdBuffer)
        {
            const auto id = command.GetTexID();
            if (command.UserCallback || command.ElemCount == 0 || id == atlas || id == ImTextureID_Invalid) continue;
            require(image == ImTextureID_Invalid || image == id, "Unexpected extra user texture");
            image = id;
        }
    }
    require(image != ImTextureID_Invalid, "Camera image was not drawn");

    // OpenGL 3.3 で使える経路で読む．小さいテスト画像全体を読み，中心だけ比較する．
    GLint previous = 0, pack_buffer = 0;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &previous);
    glGetIntegerv(0x88ED, &pack_buffer); // GL_PIXEL_PACK_BUFFER_BINDING
    require(pack_buffer == 0, "Unexpected pixel-pack buffer");
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(image));
    GLint width = 0, height = 0;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &width);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &height);
    require(width == 96 && height == 64, "Unexpected camera texture size");
    std::vector<std::uint8_t> pixels(static_cast<std::size_t>(width) * height * 4);
    glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(previous));
    require(glGetError() == GL_NO_ERROR, "Camera texture read failed");
    const std::size_t offset = (static_cast<std::size_t>(height / 2) * width + width / 2) * 4;
    return {pixels[offset], pixels[offset + 1], pixels[offset + 2], pixels[offset + 3]};
}

void run()
{
    renderer::simple_raytracer::RenderConfig config;
    config.renderer.extent = {96, 64};
    config.renderer.visualization = renderer::simple_raytracer::Visualization::geometric_normal;
    config.camera.projection = renderer::camera::Orthographic{2.0f};
    auto application = renderer::simple_raytracer::make_viewer_application(config, u8"" RENDERER_MODULE_DIRECTORY);
    rv::ViewerOptions options;
    options.visible = false;
    options.vsync = false;
    options.validation = true;
    rv::Viewer viewer(std::move(application), options);

    require(!viewer.camera_settings(), "Camera settings were available before the source initialized");
    bool early_update_rejected = false;
    try { viewer.set_camera_settings(config.camera); }
    catch (const std::logic_error&) { early_update_rejected = true; }
    require(early_update_rejected, "Camera update was accepted before source initialization");

    wait_for_image(viewer, 1);
    const auto source_camera = viewer.camera_settings();
    require(source_camera && std::holds_alternative<renderer::camera::Orthographic>(source_camera->projection),
        "Viewer did not use the source's initial camera");
    const auto initial = displayed_center();
    // +Z を向く幾何法線の (0.5, 0.5, 1) を sRGB8 に変換した画素．
    require(std::abs(static_cast<int>(initial[0]) - 188) <= 1
        && std::abs(static_cast<int>(initial[1]) - 188) <= 1 && initial[2] == 255 && initial[3] == 255,
        "Viewer did not start in geometric normal mode");

    // 次の update 前の変更は最新の 1 件に集約される．中間のカメラでは中心が三角形に当たる．
    auto moved = config.camera;
    moved.pose.position.x = moved.pose.target.x = 0.25f;
    viewer.set_camera_settings(moved);
    moved.pose.position.x = moved.pose.target.x = 3.0f;
    viewer.set_camera_settings(moved);
    wait_for_image(viewer, 2);
    const auto background = displayed_center();
    constexpr std::array<int, 3> expected_background{39, 48, 63}; // miss の RGB を sRGB8 にした値．
    for (std::size_t channel = 0; channel < expected_background.size(); ++channel)
    {
        require(std::abs(static_cast<int>(background[channel]) - expected_background[channel]) <= 1,
            "Latest camera was not applied to the displayed image");
    }
    require(background[3] == 255, "Background is not opaque");

    viewer.reset_camera();
    wait_for_image(viewer, 3);
    require(displayed_center() == initial, "Reset did not restore the initial camera image");

    auto invalid = config.camera;
    invalid.pose.target = invalid.pose.position;
    bool rejected = false;
    try { viewer.set_camera_settings(invalid); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Viewer accepted invalid camera settings");
    const auto current = viewer.camera_settings();
    require(current && current->pose.target.z == config.camera.pose.target.z,
        "Invalid input changed the current camera");
    for (int frame = 0; frame < 4; ++frame)
    {
        require(viewer.update(), "Viewer closed after invalid input");
        if (const auto error = viewer.status().error) std::rethrow_exception(error);
        require(viewer.statistics().received_images == 3 && viewer.statistics().display_updates == 3,
            "Invalid camera input scheduled rendering");
    }
    viewer.set_visualization(0); // Mesh ID
    wait_for_image(viewer, 4);
    require(displayed_center() != initial, "Mesh ID display was not applied");
    viewer.set_visualization(1); // Geometric normal
    wait_for_image(viewer, 5);
    require(displayed_center() == initial, "Geometric normal display was not restored");

    viewer.request_close();
    require(!viewer.update(), "Viewer ignored close request");
}
} // namespace

int main()
{
    try
    {
        run();
        std::cout << "Camera viewer: PASS (coalesced update, displayed image, reset, invalid input)\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Camera viewer test failed: " << error.what() << '\n';
        return 1;
    }
}
