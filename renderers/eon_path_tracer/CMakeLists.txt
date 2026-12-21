renderer_require_scene_io()
renderer_require_cuda_sampling()

add_library(renderer_eon_path_tracer STATIC app/config.cpp app/render.cpp)
renderer_configure_host(renderer_eon_path_tracer)
target_include_directories(renderer_eon_path_tracer PUBLIC app shared)
target_link_libraries(renderer_eon_path_tracer PUBLIC
    renderer::scene_io renderer::app_support renderer::emitter renderer::bsdf
    PRIVATE renderer::optix_backend renderer::optix_scene renderer::image_io renderer::gpu_app_support)

renderer_add_optix_module(renderer_eon_path_tracer_module device/programs.cu
    STAGE_AS eon_path_tracer/programs.optixir)
target_include_directories(renderer_eon_path_tracer_module PRIVATE shared)
target_link_libraries(renderer_eon_path_tracer_module PRIVATE
    "$<COMPILE_ONLY:renderer::camera>" "$<COMPILE_ONLY:renderer::optix_scene>"
    renderer::bsdf renderer::emitter cuda_sampling::cuda_sampling)
renderer_require_gpu_module(renderer_eon_path_tracer renderer_eon_path_tracer_module
    RENDERER_EON_PATH_TRACER_MODULE_PATH)

renderer_add_application(eon_path_tracer_cli
    SOURCES app/main.cpp LINK renderer_eon_path_tracer)
add_custom_command(TARGET eon_path_tracer_cli POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${CMAKE_CURRENT_SOURCE_DIR}/EON_LICENSE.txt" "$<TARGET_FILE_DIR:eon_path_tracer_cli>/EON_LICENSE.txt"
    VERBATIM)

if(BUILD_TESTING)
    renderer_add_test(eon_path_sampling
        SOURCES tests/sampling_test.cpp
        LINK renderer::bsdf renderer::emitter
        LABELS cpu eon_path_tracer)
endif()

if(BUILD_TESTING AND RENDERER_ENABLE_GPU_TESTS)
    renderer_add_cuda_module(renderer_eon_atc5_probe tests/atc5_probe.cu
        STAGE_AS tests/eon_atc5_probe.fatbin)
    renderer_add_test(eon_atc5_gpu
        SOURCES tests/atc5_gpu_test.cpp
        LINK cuda_driver_wrapper::cuda_driver_wrapper
        ARGS "$<TARGET_OBJECTS:renderer_eon_atc5_probe>"
        LABELS gpu eon_path_tracer)
    add_dependencies(renderer_eon_atc5_gpu_test renderer_eon_atc5_probe)
endif()
