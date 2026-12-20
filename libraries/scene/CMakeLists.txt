add_library(renderer_scene INTERFACE)
add_library(renderer::scene ALIAS renderer_scene)
target_compile_features(renderer_scene INTERFACE cxx_std_20)
target_include_directories(renderer_scene INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_scene INTERFACE cuda_render_math::cuda_render_math)

# 接線生成を使うホスト側のターゲットだけが MikkTSpace をリンクする．
add_library(renderer_tangent_space STATIC src/tangent_space.cpp)
add_library(renderer::tangent_space ALIAS renderer_tangent_space)
renderer_configure_host(renderer_tangent_space)
target_link_libraries(renderer_tangent_space PUBLIC renderer::scene PRIVATE MikkTSpace::MikkTSpace)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
