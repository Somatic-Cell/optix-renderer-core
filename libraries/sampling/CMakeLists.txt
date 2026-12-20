add_library(renderer_sampling INTERFACE)
add_library(renderer::sampling ALIAS renderer_sampling)
target_include_directories(renderer_sampling INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_sampling INTERFACE cuda_render_math::cuda_render_math)

if(BUILD_TESTING)
    renderer_add_test(geometry_sampling
        SOURCES tests/geometry_test.cpp
        LINK renderer::sampling
        LABELS cpu sampling)
endif()