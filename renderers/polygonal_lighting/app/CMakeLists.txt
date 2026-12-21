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