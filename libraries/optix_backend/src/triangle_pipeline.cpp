#include <renderer/optix_backend/triangle_pipeline.hpp>

#include <stdexcept>
#include <vector>

namespace renderer::optix_backend
{
namespace
{
OptixPipelineCompileOptions compile_options(unsigned int payload_values)
{
    OptixPipelineCompileOptions options{};
    options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    options.numPayloadValues = payload_values;
    options.numAttributeValues = 2;
    options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    options.pipelineLaunchParamsVariableName = "params";
    options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
    return options;
}

OptixModuleCompileOptions module_options()
{
    OptixModuleCompileOptions options{};
    options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
    return options;
}

OptixPipelineLinkOptions link_options()
{
    OptixPipelineLinkOptions options{};
    options.maxTraceDepth = 1;
    return options;
}

std::vector<OptixProgramGroupDesc> program_descriptions(OptixModule module,
    const TrianglePipelinePrograms& programs)
{
    if (programs.hitgroups.empty())
        throw std::invalid_argument("A triangle pipeline requires at least one hitgroup");
    std::vector<OptixProgramGroupDesc> groups(2 + programs.hitgroups.size());
    groups[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    groups[0].raygen.module = module;
    groups[0].raygen.entryFunctionName = programs.raygen;
    groups[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    groups[1].miss.module = module;
    groups[1].miss.entryFunctionName = programs.miss;
    for (std::size_t i = 0; i < programs.hitgroups.size(); ++i)
    {
        const auto& hit = programs.hitgroups[i];
        auto& group = groups[2 + i];
        group.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        group.hitgroup.moduleCH = hit.closest_hit ? module : nullptr;
        group.hitgroup.entryFunctionNameCH = hit.closest_hit;
        group.hitgroup.moduleAH = hit.any_hit ? module : nullptr;
        group.hitgroup.entryFunctionNameAH = hit.any_hit;
    }
    return groups;
}
} // namespace

TrianglePipeline::TrianglePipeline(const DeviceContext& context, std::span<const char> module_code,
    const TrianglePipelinePrograms& programs)
    : TrianglePipeline(context, module_code, programs, compile_options(programs.payload_values))
{}

TrianglePipeline::TrianglePipeline(const DeviceContext& context, std::span<const char> module_code,
    const TrianglePipelinePrograms& programs, const OptixPipelineCompileOptions& options)
    : module_(context, module_code, module_options(), options),
      pipeline_(context, program_descriptions(module_.handle(), programs), options,
          link_options(), {.max_traversable_graph_depth = 2}),
      hitgroup_count_(programs.hitgroups.size())
{}
} // namespace renderer::optix_backend
