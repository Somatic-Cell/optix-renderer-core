add_library(renderer_simple_raytracer_types INTERFACE)
add_library(renderer::simple_raytracer_types ALIAS renderer_simple_raytracer_types)
target_include_directories(renderer_simple_raytracer_types INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/types/include")

renderer_require_mesh_io()
add_library(renderer_simple_raytracer STATIC src/pipeline.cpp src/render_session.cpp)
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
    PRIVATE
        renderer::mesh_io
        renderer::optix_scene
)

renderer_add_optix_module(renderer_simple_raytracer_module device/programs.cu
    STAGE_AS simple_raytracer/programs.optixir)
target_include_directories(renderer_simple_raytracer_module PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/shared")
# デバイス側はカメラのヘッダだけを使う
target_link_libraries(renderer_simple_raytracer_module PRIVATE
    renderer::simple_raytracer_types
    "$<COMPILE_ONLY:renderer::camera>"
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
