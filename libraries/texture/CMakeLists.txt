add_library(renderer_texture STATIC
    src/upload_texture.cpp
    src/texture_cache.cpp
)
add_library(renderer::texture ALIAS renderer_texture)
renderer_configure_host(renderer_texture)
target_include_directories(renderer_texture PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_texture
    PUBLIC renderer::image_types cuda_driver_wrapper::cuda_driver_wrapper
    PRIVATE renderer::image_io
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
