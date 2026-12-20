renderer_add_test(texture_upload
    SOURCES texture_upload_test.cpp
    LINK renderer::texture renderer::image_io
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/../../image_io/tests/data"
    LABELS gpu texture)
