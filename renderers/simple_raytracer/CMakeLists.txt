add_library(renderer_simple_raytracer_types INTERFACE)
add_library(renderer::simple_raytracer_types ALIAS renderer_simple_raytracer_types)
target_include_directories(renderer_simple_raytracer_types INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/types/include")

renderer_require_scene_io()
renderer_require_cuda_sampling()
add_library(renderer_simple_raytracer STATIC src/render_session.cpp)
add_library(renderer::simple_raytracer ALIAS renderer_simple_raytracer)
renderer_configure_host(renderer_simple_raytracer)
target_include_directories(renderer_simple_raytracer
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shared"
)
target_link_libraries(renderer_simple_raytracer
    PUBLIC
        renderer::simple_raytracer_types
        renderer::camera
        renderer::optix_backend
        renderer::gpu
        renderer::image_types
        renderer::task_execution
        renderer::scene
    PRIVATE
        renderer::emitter_sampling
        renderer::tangent_space
        renderer::optix_scene
)

renderer_add_optix_module(renderer_simple_raytracer_module device/programs.cu
    STAGE_AS simple_raytracer/programs.optixir)
target_include_directories(renderer_simple_raytracer_module PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shared")
# デバイスでは共有するシーン表と BSDF のヘッダを使う．
target_link_libraries(renderer_simple_raytracer_module PRIVATE
    renderer::simple_raytracer_types
    "$<COMPILE_ONLY:renderer::camera>"
    "$<COMPILE_ONLY:renderer::optix_scene>"
    renderer::bsdf
    renderer::sampling
    renderer::emitter
    renderer::interaction
    cuda_sampling::cuda_sampling
    renderer::image_types
)
renderer_require_gpu_module(renderer_simple_raytracer renderer_simple_raytracer_module
    RENDERER_SIMPLE_RAYTRACER_MODULE_PATH)
add_subdirectory(config)
if(RENDERER_BUILD_VIEWER)
    add_subdirectory(viewer)
endif()
add_subdirectory(app)
if(BUILD_TESTING)
    add_subdirectory(tests)
endif()