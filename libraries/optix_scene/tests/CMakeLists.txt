renderer_add_test(optix_triangle_scene
    SOURCES triangle_scene_test.cpp
    LINK renderer::optix_scene
    LABELS gpu optix mesh)

if(RENDERER_ENABLE_GPU_TESTS)
    renderer_require_mesh_io()
    renderer_add_cuda_module(renderer_material_sampling_module material_sampling.cu
        STAGE_AS tests/material_sampling.fatbin)
    target_link_libraries(renderer_material_sampling_module PRIVATE "$<COMPILE_ONLY:renderer::optix_scene>")
    renderer_add_test(optix_material_sampling
        SOURCES material_sampling_test.cpp
        LINK renderer::optix_scene renderer::mesh_io renderer::tangent_space
        ARGS "$<TARGET_OBJECTS:renderer_material_sampling_module>"
             "${CMAKE_CURRENT_SOURCE_DIR}/../../mesh_io/tests/data/material_instances.gltf"
             "${CMAKE_CURRENT_SOURCE_DIR}/../../image_io/tests/data"
        LABELS gpu optix material)
    add_dependencies(renderer_optix_material_sampling_test renderer_material_sampling_module)
endif()
