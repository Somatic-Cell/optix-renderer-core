renderer_add_test(optix_triangle_scene
    SOURCES triangle_scene_test.cpp
    LINK renderer::optix_scene
    LABELS gpu optix mesh)
