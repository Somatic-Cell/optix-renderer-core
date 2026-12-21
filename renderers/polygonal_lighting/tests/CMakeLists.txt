renderer_add_test(polygonal_lighting_scene
    SOURCES scene_test.cpp
    LINK renderer::polygonal_lighting_config renderer::emitter_sampling renderer::tangent_space renderer::sampling renderer::bsdf
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/../configs/eon.json"
    LABELS cpu scene polygonal_lighting)

renderer_add_test(polygonal_lighting_reference
    APPLICATION
    SOURCES reference_test.cpp
    LINK renderer::polygonal_lighting renderer::bsdf
    LABELS gpu optix light polygonal_lighting)

# ビルドターゲット名と CTest の登録名は異なる．実行前に必要な実行ファイルも用意する．
set(test_targets renderer_polygonal_lighting_scene_test)
if(TARGET renderer_polygonal_lighting_reference_test)
    list(APPEND test_targets renderer_polygonal_lighting_reference_test)
    message(STATUS "polygonal_lighting tests: CPU + GPU")
else()
    message(STATUS "polygonal_lighting tests: CPU only (RENDERER_ENABLE_GPU_TESTS=OFF)")
endif()
add_custom_target(check_polygonal_lighting
    COMMAND "${CMAKE_CTEST_COMMAND}" --test-dir "${CMAKE_BINARY_DIR}" -C "$<CONFIG>"
        -L polygonal_lighting --no-tests=error --output-on-failure
    USES_TERMINAL VERBATIM)

add_dependencies(check_polygonal_lighting ${test_targets})