#include "config.hpp"
#include <renderer/app_support/cli.hpp>

int RENDERER_CLI_ENTRY_POINT(int argc, std::filesystem::path::value_type** argv)
{
    return renderer::app_support::run_cli(argc, argv, "eon_path_tracer_cli",
        u8"" RENDERER_MODULE_DIRECTORY, renderer::eon_path_tracer::run);
}
