add_library(renderer_config_io STATIC 
    src/json_document.cpp
    src/json_path.cpp
)
add_library(renderer::config_io ALIAS renderer_config_io)

renderer_configure_host(renderer_config_io)
target_include_directories(renderer_config_io
    PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(renderer_config_io
    PUBLIC nlohmann_json::nlohmann_json
)

if(BUILD_TESTING)
    renderer_add_test(json_array_codec SOURCES tests/json_array_codec_test.cpp
        LINK renderer::config_io LABELS cpu config)
endif()