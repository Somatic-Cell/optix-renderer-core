renderer_add_test(polygonal_lighting_scene
    SOURCES scene_test.cpp
    LINK renderer::polygonal_lighting_config renderer::emitter_sampling renderer::tangent_space
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/../configs/eon.json"
    LABELS cpu scene polygonal_lighting)

renderer_add_test(polygonal_lighting_reference
    APPLICATION
    SOURCES reference_test.cpp
    LINK renderer::polygonal_lighting renderer::bsdf
    LABELS gpu optix light polygonal_lighting)
