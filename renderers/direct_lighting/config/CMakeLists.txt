add_library(renderer_direct_lighting_config STATIC src/config.cpp)
add_library(renderer::direct_lighting_config ALIAS renderer_direct_lighting_config)
renderer_configure_host(renderer_direct_lighting_config)
target_include_directories(renderer_direct_lighting_config PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_direct_lighting_config PUBLIC
    renderer::direct_lighting_settings
    renderer::app_support
)
