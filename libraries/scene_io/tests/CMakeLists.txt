renderer_add_test(scene_io
    SOURCES scene_io_test.cpp
    LINK renderer::scene_io renderer::mesh_io
    LABELS cpu scene config)
target_compile_definitions(renderer_scene_io_test PRIVATE
    RENDERER_SCENE_IO_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data"
    RENDERER_SCENE_IO_MESH_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/../../mesh_io/tests/data")
