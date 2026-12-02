add_library(renderer_ray_types INTERFACE)
add_library(renderer::ray_types ALIAS renderer_ray_types)
target_compile_features(renderer_ray_types INTERFACE cxx_std_20)
target_include_directories(renderer_ray_types INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(renderer_ray_types INTERFACE
    cuda_render_math::cuda_render_math
)
