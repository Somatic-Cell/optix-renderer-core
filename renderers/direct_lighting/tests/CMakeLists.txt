renderer_add_test(direct_lighting_config_io
    SOURCES config_io_test.cpp
    LINK renderer::direct_lighting_config
    ARGS "${CMAKE_CURRENT_SOURCE_DIR}/../configs/two_lights.json"
    LABELS cpu config direct_lighting)

renderer_add_test(direct_lighting_render
    APPLICATION
    SOURCES direct_render_test.cpp
    LINK renderer::direct_lighting
    LABELS gpu optix direct_lighting)

renderer_add_test(direct_lighting_cli_smoke
    COMMAND "${CMAKE_COMMAND}" "-DEXECUTABLE=$<TARGET_FILE:direct_lighting_cli>"
        "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/cli-smoke/$<CONFIG>"
        "-DSCENE_CONFIG=${CMAKE_CURRENT_SOURCE_DIR}/../configs/two_lights.json"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cli_smoke.cmake"
    LABELS gpu optix direct_lighting)
