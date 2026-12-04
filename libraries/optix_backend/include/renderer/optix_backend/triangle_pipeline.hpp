#pragma once

#include <renderer/optix_backend/module.hpp>
#include <renderer/optix_backend/pipeline.hpp>

namespace renderer::optix_backend
{
struct TrianglePipelinePrograms
{
    const char* raygen;
    const char* miss;
    const char* closest_hit;
    const char* any_hit = nullptr;
    unsigned int payload_values;
};

// 単一モジュールの三角形用パイプライン．1 段のインスタンス化と，
// raygen からの順次トレースに対応する．複数回のトレースで同じ hitgroup を利用できる．
class TrianglePipeline final
{
public:
    TrianglePipeline(const DeviceContext& context, std::span<const char> module_code,
        const TrianglePipelinePrograms& programs);

    [[nodiscard]] OptixPipeline handle() const noexcept { return pipeline_.handle(); }
    [[nodiscard]] OptixProgramGroup raygen_program() const { return pipeline_.program_group(0); }
    [[nodiscard]] OptixProgramGroup miss_program() const { return pipeline_.program_group(1); }
    [[nodiscard]] OptixProgramGroup hitgroup_program() const { return pipeline_.program_group(2); }
private:
    TrianglePipeline(const DeviceContext& context, std::span<const char> module_code,
        const TrianglePipelinePrograms& programs, const OptixPipelineCompileOptions& options);

    // pipeline_ を先に破棄するため，module_ を先に宣言する．
    Module module_;
    Pipeline pipeline_;
};
} // namespace renderer::optix_backend
