renderer_add_test(new_png
    SOURCES new_png_test.cpp
    LINK renderer::image_io fpng::fpng
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/png_test_data/$<CONFIG>"
    LABELS cpu image)

renderer_add_test(image_reader
    SOURCES image_reader_test.cpp
    LINK renderer::image_io
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/data"
    LABELS cpu image)

renderer_add_test(new_exr
    SOURCES new_exr_test.cpp
    LINK renderer::image_io
    ARGS "${CMAKE_CURRENT_BINARY_DIR}/exr_test_data/$<CONFIG>"
    LABELS cpu image)

