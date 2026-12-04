#pragma once

#include <renderer/render_execution/render_session.hpp>
#include <renderer/render_viewer/application.hpp>

#include <concepts>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <utility>

namespace renderer::render_viewer
{

template<class S>
concept CameraSession = requires(S& session, const S& source, const camera::Settings& settings)
{
    { source.camera_settings() } -> std::convertible_to<camera::Settings>;
    { session.set_camera(settings) } -> std::same_as<void>;
};

// 表示には，GPU に投入済みの画像と，表示処理が同じコンテキストを使うための情報が必要
template<class S>
concept ViewerSession = render_execution::RenderSessionFor<S, gpu::SubmittedRGB32fImage> && requires(const S& source)
{
    { source.context() } -> std::convertible_to<CUcontext>;
    { source.context_lifetime() } -> std::convertible_to<std::shared_ptr<const void>>;
    { source.extent() } -> std::same_as<ImageExtent>;
    { source.frame_slot_count() } -> std::convertible_to<std::uint32_t>;
} && (CameraSession<S> || (
    !requires(const S& source) { source.camera_settings(); }
    && ! requires(S& session, const camera::Settings& settings) { session.set_camera(settings); }
));

template<ViewerSession S>
class SessionFrameSource final : public FrameSource
{
public:
    // セッションを最終的な所有先に直接構築し，移動不能なレンダラも扱えるようにする
    template<class... Args> requires std::constructible_from<S, Args...>
    explicit SessionFrameSource(Args&&... args) : session_(std::forward<Args>(args)...) 
    {
        if(session_.frame_slot_count() < 2)
        {
            throw std::invalid_argument("The viewer requires at least two frame slots");
        }
    }

    [[nodiscard]] SourceInfo info() const override
    {
        SourceInfo result{
            session_.context(), 
            session_.context_lifetime(), 
            session_.extent(), 
            std::nullopt
        };

        if constexpr (CameraSession<S>)
        {
            result.camera = session_.camera_settings();
        }
        return result;
    }

    void set_camera(const camera::Settings& settings) override
    {
        if constexpr (CameraSession<S>)
        {
            session_.set_camera(settings);
        }
        else
        {
            FrameSource::set_camera(settings);
        }
    }

    [[nodiscard]] bool try_advance() override 
    { 
        return session_.try_advance(); 
    }

    void wait_for_frame_slot(std::stop_token stop) override {
        session_.wait_for_frame_slot(stop);
    }

    [[nodiscard]] std::optional<gpu::SubmittedRGB32fImage> take_latest_image() override
    {
        return session_.take_latest_image();
    }
    [[nodiscard]] task_execution::MaintenanceStatus collect() override { return session_.collect(); }

private:
    S session_;
};

} // namespace renderer::render_viewer
