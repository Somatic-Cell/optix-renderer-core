add_library(renderer_simple_raytracer_config STATIC src/config.cpp)
add_library(renderer::simple_raytracer_config ALIAS renderer_simple_raytracer_config)

renderer_configure_host(renderer_simple_raytracer_config)

target_include_directories(renderer_simple_raytracer_config PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

target_link_libraries(renderer_simple_raytracer_config PUBLIC 
    renderer::simple_raytracer_types
    renderer::scene_io
    renderer::app_support 
    renderer::camera
)
