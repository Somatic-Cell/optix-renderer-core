add_library(renderer_scene INTERFACE)
add_library(renderer::scene ALIAS renderer_scene)
target_compile_features(renderer_scene INTERFACE cxx_std_20)
target_include_directories(renderer_scene INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_scene INTERFACE cuda_render_math::cuda_render_math)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
