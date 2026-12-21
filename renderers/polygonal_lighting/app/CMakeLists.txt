renderer_add_application(polygonal_lighting_cli
    SOURCES main.cpp
    LINK
        renderer::polygonal_lighting
        renderer::polygonal_lighting_config
        renderer::image_processing
        renderer::image_export
        renderer::gpu_app_support
)

if(RENDERER_BUILD_VIEWER)
    renderer_add_application(polygonal_lighting_viewer
        SOURCES viewer_main.cpp
        LINK renderer::polygonal_lighting_viewer_application
    )
endif()

# 公開 LUT をバイナリに埋め込むため，再配布用のライセンスも同梱する
foreach(app IN ITEMS polygonal_lighting_cli polygonal_lighting_viewer)
    if(TARGET ${app})
        add_custom_command(TARGET ${app} POST_BUILD
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/../data/ltc/LICENSE.txt"
                "$<TARGET_FILE_DIR:${app}>/LTC_LICENSE.txt"
            COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/../data/eon/LICENSE.txt"
                "$<TARGET_FILE_DIR:${app}>/EON_LICENSE.txt"
            VERBATIM)
    endif()
endforeach()