add_library(renderer_camera STATIC src/camera.cpp)
add_library(renderer::camera ALIAS renderer_camera)

renderer_configure_host(renderer_camera)

target_include_directories(renderer_camera PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(renderer_camera PUBLIC
    renderer::image_types
    renderer::ray_types
    cuda_render_math::cuda_render_math
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()