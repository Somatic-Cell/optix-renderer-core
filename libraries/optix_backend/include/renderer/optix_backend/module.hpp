#pragma once 

#include <renderer/optix_backend/device_context.hpp>

#include <span>

namespace renderer::optix_backend
{

// OptiX IR または ptx から作成したモジュールを所有する
// 利用者は DeviceContext をこのオブジェクトより長く所有すること
class Module final
{
public:
    Module(
        const DeviceContext&                context, 
        std::span<const char>               code,
        const OptixModuleCompileOptions&    module_options,
        const OptixPipelineCompileOptions&  pipeline_options
    );
    ~Module() noexcept;

    Module(const Module&)               = delete;
    Module& operator=(const Module&)    = delete;
    Module(Module&&)                    = delete;
    Module& operator=(Module&&)         = delete;

    [[nodiscard]] OptixModule handle() const noexcept { return module_; }

private:
    void close_noexcept() noexcept;

    CUcontext   cuda_context_   = nullptr;
    OptixModule module_         = nullptr;
};

} // namespace renderer::optix_backend