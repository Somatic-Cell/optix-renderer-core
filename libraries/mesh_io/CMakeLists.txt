renderer_require_submodule(ext/assimp CMakeLists.txt)
block()
    # 各 CLI / ビューアがモデルを読めるように，Assimp を静的にリンクする．
    set(BUILD_SHARED_LIBS OFF)
    set(ASSIMP_INSTALL OFF)
    set(ASSIMP_BUILD_TESTS OFF)
    set(ASSIMP_BUILD_ASSIMP_TOOLS OFF)
    set(ASSIMP_NO_EXPORT ON)
    set(ASSIMP_WARNINGS_AS_ERRORS OFF)
    set(ASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT OFF)
    set(ASSIMP_BUILD_OBJ_IMPORTER ON)
    set(ASSIMP_BUILD_PLY_IMPORTER ON)
    set(ASSIMP_BUILD_GLTF_IMPORTER ON)
    set(ASSIMP_BUILD_FBX_IMPORTER ON)
    set(ASSIMP_BUILD_STL_IMPORTER ON)
    add_subdirectory("${renderer_SOURCE_DIR}/ext/assimp"
        "${renderer_BINARY_DIR}/assimp-build" EXCLUDE_FROM_ALL)
endblock()

add_library(renderer_mesh_io STATIC
    src/load_triangle_scene.cpp
    src/read_material.cpp
)
add_library(renderer::mesh_io ALIAS renderer_mesh_io)
renderer_configure_host(renderer_mesh_io)

target_include_directories(renderer_mesh_io PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(renderer_mesh_io
    PUBLIC renderer::scene
    PRIVATE assimp::assimp)

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
