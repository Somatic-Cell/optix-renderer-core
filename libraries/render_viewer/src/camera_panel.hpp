#pragma once

#include <renderer/camera/settings.hpp>

#include <string>

namespace renderer::render_viewer
{

struct CameraMotion
{
    // ドラッグ量は表示画像の高さで割った値．zoom はホイールのステップ数
    float orbit_x = 0.0f;
    float orbit_y = 0.0f;
    float pan_x = 0.0f;
    float pan_y = 0.0f;
    float zoom = 0.0f;
};

// UI スレッドが所有する
// 無効な編集中の値と，最後の有効な設定を区別して保持する
class CameraPanel final
{
public:
    CameraPanel(const camera::Settings& initial, ImageExtent extent);

    void set_settings(const camera::Settings& settings);
    [[nodiscard]] bool select_projection(camera::ProjectionKind projection);
    void reset();
    [[nodiscard]] const camera::Settings& settings() const noexcept { return settings_; }
    [[nodiscard]] const camera::Camera& prepared() const noexcept { return prepared_; }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }

    // 有効な変更があれば true を返す．呼び出し側は prepared() を描画リクエストに渡す
    [[nodiscard]] bool draw();
    [[nodiscard]] bool navigate(const CameraMotion& motion);

private:
    [[nodiscard]] bool accept_edit(const camera::Settings& settings);

    camera::Settings initial_;
    camera::Settings settings_;
    camera::Settings draft_;
    camera::Camera prepared_;
    ImageExtent extent_;
    camera::Pinhole pinhole_;
    camera::Orthographic orthographic_;
    std::string error_;
};

} // namespace renderer::render_viewer
