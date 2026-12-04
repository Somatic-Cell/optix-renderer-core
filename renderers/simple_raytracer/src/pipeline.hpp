#pragma once 

#include <renderer/optix_backend/module.hpp>
#include <renderer/optix_backend/pipeline.hpp>

#include <span>

namespace renderer::simple_raytracer::detail
{

class Pipeline final
{
public:
    Pipeline(const optix_backend::DeviceContext& context, std::span<const char> module_code);

    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    Pipeline(Pipeline&&) = delete;
    Pipeline& operator=(Pipeline&&) = delete;

    [[nodiscard]] OptixPipeline handle()                const noexcept { return pipeline_.handle(); }
    [[nodiscard]] OptixProgramGroup raygen_program()    const { return pipeline_.program_group(0); }
    [[nodiscard]] OptixProgramGroup miss_program()      const { return pipeline_.program_group(1); }
    [[nodiscard]] OptixProgramGroup hitgroup_program()  const { return pipeline_.program_group(2); }
private:
    Pipeline(const optix_backend::DeviceContext& context, std::span<const char> module_code,
        const OptixPipelineCompileOptions& compile_options);

    // メンバは宣言の順番と逆の順序で破棄されるので，module_ を先に宣言する
    optix_backend::Module       module_;
    optix_backend::Pipeline     pipeline_;
};

} // namespace renderer::simple_raytracer::detail