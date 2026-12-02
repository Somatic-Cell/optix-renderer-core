#pragma once

#include <renderer/optix_backend/device_context.hpp>

#include <cstddef>
#include <span>
#include <vector>

namespace renderer::optix_backend
{
struct PipelineStackDepths
{
    unsigned int max_continuation_callable_depth    = 0;
    unsigned int max_direct_callable_depth          = 0;
    unsigned int max_traversable_graph_depth        = 0;
};

// プログラム群と，それらとリンクした OptiX pipeline を所有する
// 利用者は DeviceContext と記述子が参照するモジュールをこのオブジェクトよりも長く保持し，
// パイプラインを使う GPU の処理の完了を待ってから破棄すること
// プログラム名，種類，コンパイル設定の選択は呼び出し元で行う
class Pipeline final
{
public:
    Pipeline(
        const DeviceContext& context,
        std::span<const OptixProgramGroupDesc>  descriptions,
        const OptixPipelineCompileOptions&      compile_options,
        const OptixPipelineLinkOptions&         link_options,
        const PipelineStackDepths&              stack_depths = {},
        const OptixProgramGroupOptions&         group_options = {}
    );
    ~Pipeline() noexcept;

    Pipeline(const Pipeline&)               = delete;
    Pipeline& operator=(const Pipeline&)    = delete;
    Pipeline(Pipeline&&)                    = delete;
    Pipeline& operator=(Pipeline&&)         = delete;

    [[nodiscard]] OptixPipeline handle() const noexcept { return pipeline_; }
    [[nodiscard]] OptixProgramGroup program_group(std::size_t index) const;

private:
    void close_noexcept() noexcept;

    CUcontext                       cuda_context_   = nullptr;
    std::vector<OptixProgramGroup>  groups_;
    OptixPipeline                   pipeline_       = nullptr;
};

} // namespace renderer::optix_backend