renderer_require_submodule(ext/stb stb_image.h)
renderer_require_submodule(ext/tinyddsloader tinyddsloader.h)
renderer_require_submodule(ext/openexr CMakeLists.txt)

block()
    set(BUILD_SHARED_LIBS OFF)
    set(OPENEXR_BUILD_TOOLS OFF)
    set(OPENEXR_BUILD_EXAMPLES OFF)
    set(OPENEXR_INSTALL OFF)
    # Imath 未導入の環境で main を取得しないように，取得先のバージョンを固定する
    set(OPENEXR_IMATH_TAG v3.2.3 CACHE STRING "Imath version used by OpenEXR")
    add_subdirectory("${renderer_SOURCE_DIR}/ext/openexr"
        "${renderer_BINARY_DIR}/openexr-build" EXCLUDE_FROM_ALL)
endblock()

add_library(renderer_image_io STATIC
    src/png_writer.cpp
    src/image_reader.cpp
    src/stb_reader.cpp
    src/dds_reader.cpp
    src/exr_reader.cpp
    src/exr_writer.cpp
)
add_library(renderer::image_io ALIAS renderer_image_io)
renderer_configure_host(renderer_image_io)
target_include_directories(renderer_image_io PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_include_directories(renderer_image_io SYSTEM PRIVATE
    "${renderer_SOURCE_DIR}/ext/stb"
    "${renderer_SOURCE_DIR}/ext/tinyddsloader"
)
target_link_libraries(renderer_image_io
    PUBLIC renderer::image_types
    PRIVATE fpng::fpng Threads::Threads OpenEXR::OpenEXR
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()

