add_library(renderer_optix_scene STATIC 
    src/triangle_scene.cpp 
    src/surface_tables.cpp 
    src/mesh_light_tables.cpp
)

add_library(renderer::optix_scene ALIAS renderer_optix_scene)
renderer_configure_host(renderer_optix_scene)
target_include_directories(renderer_optix_scene PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")

target_link_libraries(renderer_optix_scene PUBLIC 
    renderer::scene 
    renderer::texture
    renderer::interaction
    renderer::optix_backend 
    renderer::emitter_sampling
)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
