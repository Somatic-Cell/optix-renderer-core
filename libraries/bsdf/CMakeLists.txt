add_library(renderer_bsdf INTERFACE)
add_library(renderer::bsdf ALIAS renderer_bsdf)
target_include_directories(renderer_bsdf INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_bsdf INTERFACE cuda_render_math::cuda_render_math renderer::sampling)

if(BUILD_TESTING)
    renderer_add_test(lambert_bsdf SOURCES tests/lambert_test.cpp LINK renderer::bsdf LABELS cpu)
    renderer_add_test(ggx_bsdf SOURCES tests/ggx_test.cpp LINK renderer::bsdf LABELS cpu material)
endif()