renderer_add_application(simple_reaytracer_cli
    SOURCES main.cpp
    LINK
        renderer::simple_raytracer
        renderer::simple_raytracer_config
        renderer::image_processing
        renderer::image_export
        renderer::gpu_app_support
)

if(RENDERER_BUILD_VIEWER)
    renderer_add_application(simple_raytracer_viewer
        SOURCES viewer_main.cpp
        LINK renderer::simple_raytracer_viewer_application
    )
endif()