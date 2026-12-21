renderer_require_scene_io()
renderer_require_cuda_sampling()

add_library(renderer_polygonal_lighting_types STATIC src/prepare_lights.cpp)
add_library(renderer::polygonal_lighting_types ALIAS renderer_polygonal_lighting_types)
renderer_configure_host(renderer_polygonal_lighting_types)
target_link_libraries(renderer_polygonal_lighting_types PUBLIC renderer::emitter)
target_include_directories(renderer_polygonal_lighting_types PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/types/include")

include(cmake/KT2025.cmake)

add_library(renderer_polygonal_lighting STATIC src/render_session.cpp src/ltc_tables.cpp)
add_library(renderer::polygonal_lighting ALIAS renderer_polygonal_lighting)
renderer_configure_host(renderer_polygonal_lighting)
target_include_directories(renderer_polygonal_lighting
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shared")
target_link_libraries(renderer_polygonal_lighting
    PUBLIC
        renderer::polygonal_lighting_types
        renderer::camera
        renderer::gpu
        renderer::scene
    PRIVATE
        renderer::optix_backend
        renderer::optix_scene
        renderer::emitter_sampling
        renderer::tangent_space)

renderer_add_optix_module(renderer_polygonal_lighting_module device/programs.cu
    STAGE_AS polygonal_lighting/programs.optixir)
target_include_directories(renderer_polygonal_lighting_module PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shared")
target_link_libraries(renderer_polygonal_lighting_module PRIVATE
    "$<COMPILE_ONLY:renderer::polygonal_lighting_types>"
    "$<COMPILE_ONLY:renderer::camera>"
    "$<COMPILE_ONLY:renderer::optix_scene>"
    renderer::bsdf
    renderer::sampling
    renderer::emitter
    renderer::interaction
    cuda_sampling::cuda_sampling
    renderer::image_types)
renderer_require_gpu_module(renderer_polygonal_lighting renderer_polygonal_lighting_module
    RENDERER_POLYGONAL_LIGHTING_MODULE_PATH)

add_subdirectory(config)
if(RENDERER_BUILD_VIEWER)
    add_subdirectory(viewer)
endif()
add_subdirectory(app)
if(BUILD_TESTING)
    add_subdirectory(tests)
else()
    message(STATUS "polygonal_lighting tests disabled (BUILD_TESTING=OFF)")
endif()