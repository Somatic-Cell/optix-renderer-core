renderer_add_application(direct_lighting_cli
    SOURCES main.cpp
    LINK
        renderer::direct_lighting
        renderer::direct_lighting_config
        renderer::gpu_app_support
)
