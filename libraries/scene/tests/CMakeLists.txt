renderer_add_test(scene_validation
    SOURCES scene_test.cpp
    LINK renderer::scene
    LABELS cpu scene)

renderer_add_test(tangent_space
    SOURCES tangent_space_test.cpp
    LINK renderer::tangent_space
    LABELS cpu scene material)
