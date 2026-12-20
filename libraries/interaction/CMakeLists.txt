add_library(renderer_interaction INTERFACE)
add_library(renderer::interaction ALIAS renderer_interaction)
target_include_directories(renderer_interaction INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_interaction INTERFACE cuda_render_math::cuda_render_math)

if(BUILD_TESTING)
    renderer_add_test(normal_mapping
        SOURCES tests/normal_mapping_test.cpp
        LINK renderer::interaction
        LABELS cpu material)
endif()