#pragma once

#include <renderer/optix_backend/module.hpp>
#include <renderer/optix_backend/pipeline.hpp>

namespace renderer::optix_backend
{
struct TriangleHitgroup
{
    const char* closest_hit = nullptr;
    const char* any_hit = nullptr;
};

struct TrianglePipelinePrograms
{
    const char* raygen;
    const char* miss;
    std::span<const TriangleHitgroup> hitgroups; // SBT に格納する順序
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
    [[nodiscard]] std::size_t hitgroup_count() const noexcept { return hitgroup_count_; }
    [[nodiscard]] OptixProgramGroup hitgroup_program(std::size_t i) const { return pipeline_.program_group(2 + i); }
private:
    TrianglePipeline(const DeviceContext& context, std::span<const char> module_code,
        const TrianglePipelinePrograms& programs, const OptixPipelineCompileOptions& options);

    // pipeline_ を先に破棄するため，module_ を先に宣言する．
    Module module_;
    Pipeline pipeline_;
    std::size_t hitgroup_count_;
};
} // namespace renderer::optix_backend
