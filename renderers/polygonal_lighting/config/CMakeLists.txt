add_library(renderer_polygonal_lighting_config STATIC src/config.cpp)
add_library(renderer::polygonal_lighting_config ALIAS renderer_polygonal_lighting_config)

renderer_configure_host(renderer_polygonal_lighting_config)

target_include_directories(renderer_polygonal_lighting_config PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

target_link_libraries(renderer_polygonal_lighting_config PUBLIC
    renderer::polygonal_lighting_types
    renderer::scene_io
    renderer::app_support
    renderer::camera
)