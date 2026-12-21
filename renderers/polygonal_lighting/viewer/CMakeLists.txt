add_library(renderer_polygonal_lighting_viewer_application INTERFACE)
add_library(renderer::polygonal_lighting_viewer_application ALIAS renderer_polygonal_lighting_viewer_application)
target_include_directories(renderer_polygonal_lighting_viewer_application
    INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(renderer_polygonal_lighting_viewer_application INTERFACE
    renderer::render_viewer
    renderer::polygonal_lighting
    renderer::polygonal_lighting_config
)