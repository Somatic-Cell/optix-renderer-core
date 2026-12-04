renderer_require_cuda_sampling()

add_library(renderer_direct_lighting_settings INTERFACE)
add_library(renderer::direct_lighting_settings ALIAS renderer_direct_lighting_settings)
target_include_directories(renderer_direct_lighting_settings INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/settings/include")
target_link_libraries(renderer_direct_lighting_settings INTERFACE renderer::camera renderer::bsdf renderer::emitter)

renderer_require_mesh_io()
add_library(renderer_direct_lighting STATIC src/render_session.cpp)
add_library(renderer::direct_lighting ALIAS renderer_direct_lighting)
renderer_configure_host(renderer_direct_lighting)
target_include_directories(renderer_direct_lighting
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shared")
target_link_libraries(renderer_direct_lighting
    PUBLIC renderer::direct_lighting_settings renderer::gpu renderer::task_execution
    PRIVATE renderer::optix_backend renderer::optix_scene renderer::mesh_io)

renderer_add_optix_module(renderer_direct_lighting_module device/programs.cu STAGE_AS direct_lighting/programs.optixir)
target_include_directories(renderer_direct_lighting_module PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shared")
target_link_libraries(renderer_direct_lighting_module PRIVATE
    "$<COMPILE_ONLY:renderer::camera>" "$<COMPILE_ONLY:renderer::optix_scene>"
    renderer::bsdf renderer::emitter renderer::interaction
    cuda_sampling::cuda_sampling)
renderer_require_gpu_module(renderer_direct_lighting renderer_direct_lighting_module RENDERER_DIRECT_LIGHTING_MODULE_PATH)

add_subdirectory(config)
add_subdirectory(app)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
