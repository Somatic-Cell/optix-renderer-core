renderer_add_test(camera_controls
    SOURCES camera_controls_test.cpp
    LINK renderer::render_viewer
    LABELS cpu camera)
