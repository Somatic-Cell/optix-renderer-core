renderer_add_test(simple_raytracer_config_io
    SOURCES config_io_test.cpp
    LINK renderer::simple_raytracer_config
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/config_io_test_data/$<CONFIG>"
    LABELS cpu config camera simple_raytracer)

renderer_add_test(simple_raytracer_camera_render
    APPLICATION
    SOURCES camera_render_test.cpp
    LINK renderer::simple_raytracer
    LABELS gpu optix camera simple_raytracer)

renderer_add_test(simple_raytracer_camera_viewer
    APPLICATION
    SOURCES camera_viewer_test.cpp
    LINK renderer::simple_raytracer_viewer_application glfw OpenGL::GL
    LABELS viewer opengl gpu optix camera simple_raytracer
    TIMEOUT 180
    RUN_SERIAL)
