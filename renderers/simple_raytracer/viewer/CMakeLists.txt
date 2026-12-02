add_library(renderer_simple_raytracer_viewer_application INTERFACE)
add_library(renderer::simple_raytracer_viewer_application ALIAS renderer_simple_raytracer_viewer_application)
target_include_directories(renderer_simple_raytracer_viewer_application
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(renderer_simple_raytracer_viewer_application INTERFACE
    renderer::render_viewer
    renderer::simple_raytracer
    renderer::simple_raytracer_config
)
