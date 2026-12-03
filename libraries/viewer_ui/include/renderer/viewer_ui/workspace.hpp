#pragma once

#include <functional>
#include <string>

namespace renderer::viewer_ui
{

struct ActivityStatus
{
    std::string message = "Idle";
    bool busy = false;
};

struct WorkspacePanels
{
    std::function<void()>draw_render_view;
    std::function<void()>draw_inspector;
    std::function<void()>draw_file_menu;
};

class Workspace final
{
public:
    [[nodiscard]] bool draw(const WorkspacePanels& panels, const ActivityStatus& activity);
    void reset_layout() noexcept { reset_layout_ = true; };
private:
    bool reset_layout_ = false;
    double busy_started_at_ = -1.0;
};

} // namespace renderer::viewer_ui