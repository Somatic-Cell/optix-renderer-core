renderer_add_test(mesh_io
    SOURCES triangle_scene_test.cpp
    LINK renderer::mesh_io
    LABELS cpu mesh)
target_compile_definitions(renderer_mesh_io_test PRIVATE
    RENDERER_MESH_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")

renderer_add_test(mesh_io_materials
    SOURCES material_scene_test.cpp
    LINK renderer::mesh_io
    LABELS cpu mesh)
target_compile_definitions(renderer_mesh_io_materials_test PRIVATE
    RENDERER_MESH_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
