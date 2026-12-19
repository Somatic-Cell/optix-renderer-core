renderer_require_mesh_io()

add_library(renderer_scene_io STATIC
    src/scene_settings.cpp
    src/build_scene.cpp
)
add_library(renderer::scene_io ALIAS renderer_scene_io)
renderer_configure_host(renderer_scene_io)
target_include_directories(renderer_scene_io PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_scene_io
    PUBLIC renderer::scene renderer::config_io
    PRIVATE renderer::mesh_io
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
