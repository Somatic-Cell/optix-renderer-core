#include <renderer/optix_backend/module.hpp>
#include <renderer/optix_backend/error.hpp>

#include <cuda_driver_wrapper/context.hpp>

#include <optix_stubs.h>

#include <array>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <utility>

namespace renderer::optix_backend
{

Module::Module(
    const DeviceContext&                context, 
    std::span<const char>               code,
    const OptixModuleCompileOptions&    module_options,
    const OptixPipelineCompileOptions&  pipeline_options
) : cuda_context_(context.cuda_context())
{
    if(code.empty())
    {
        throw std::invalid_argument("The Optix Module is empty.");
    }

    cuda_driver_wrapper::ScopedCurrentContext current(cuda_context_);
    try
    {
        std::array<char, 8192> log{};
        std::size_t log_size = log.size();
        const OptixResult result = optixModuleCreate(
            context.handle(),
            &module_options,
            &pipeline_options,
            code.data(),
            code.size(),
            log.data(),
            &log_size,
            &module_
        );

        check_optix_log(
            result,
            "OptixModuleCreate",
            log,
            log_size
        );
        current.restore();
    }
    catch(...)
    {
        close_noexcept();
        throw;
    }
};

Module::~Module() noexcept
{
    close_noexcept();
}

void Module::close_noexcept() noexcept
{
    if(module_ == nullptr) return;
    try
    {
        cuda_driver_wrapper::ScopedCurrentContext current(cuda_context_);
        report_optix_cleanup(
            optixModuleDestroy(std::exchange(module_, nullptr)),
            "optixModuleDestroy"
        );
        current.restore();
    }
    catch(const std::exception& error)
    {
        std::fprintf(stderr, "[Optix module cleanup] %s\n", error.what());
    }
    catch(...)
    {
        std::fputs("[OptiX module cleanup] unknown failure\n", stderr);
    }
}

} // namespace renderer::optix_backend