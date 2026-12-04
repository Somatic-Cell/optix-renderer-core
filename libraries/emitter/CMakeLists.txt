add_library(renderer_emitter INTERFACE)
add_library(renderer::emitter ALIAS renderer_emitter)
target_include_directories(renderer_emitter INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_emitter INTERFACE cuda_render_math::cuda_render_math)

if(BUILD_TESTING)
    renderer_add_test(rectangle_emitter SOURCES tests/rectangle_test.cpp LINK renderer::emitter LABELS cpu)
endif()
