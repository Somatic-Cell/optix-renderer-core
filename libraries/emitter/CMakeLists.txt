add_library(renderer_emitter INTERFACE)
add_library(renderer::emitter ALIAS renderer_emitter)
target_include_directories(renderer_emitter INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_emitter INTERFACE cuda_render_math::cuda_render_math)

add_library(renderer_emitter_sampling STATIC src/mesh_lights.cpp)
add_library(renderer::emitter_sampling ALIAS renderer_emitter_sampling)
renderer_configure_host(renderer_emitter_sampling)
target_link_libraries(renderer_emitter_sampling PUBLIC renderer::emitter renderer::scene)

if(BUILD_TESTING)
    renderer_add_test(rectangle_emitter SOURCES tests/rectangle_test.cpp LINK renderer::emitter LABELS cpu)
    renderer_add_test(mesh_light_sampling SOURCES tests/mesh_lights_test.cpp
        LINK renderer::emitter_sampling cuda_sampling::cuda_sampling LABELS cpu light)
endif()