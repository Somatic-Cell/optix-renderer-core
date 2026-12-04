#include "pipeline.hpp"

#include <array>

namespace renderer::simple_raytracer::detail
{
namespace
{

OptixPipelineCompileOptions compile_options()
{
    OptixPipelineCompileOptions options{};
    options.usesMotionBlur = false;
    options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
    options.numPayloadValues = 3;
    options.numAttributeValues = 2;
    options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
    options.pipelineLaunchParamsVariableName = "params";
    options.usesPrimitiveTypeFlags = static_cast<unsigned int>(OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE);
    return options;
}

OptixModuleCompileOptions module_options()
{
    OptixModuleCompileOptions options{};
    options.optLevel    = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
    options.debugLevel  = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;
    return options;
}

OptixPipelineLinkOptions link_options()
{
    OptixPipelineLinkOptions options{};
    options.maxTraceDepth = 1;
    return options;
}

std::array<OptixProgramGroupDesc, 3> program_descriptions(OptixModule module)
{
    std::array<OptixProgramGroupDesc, 3> descriptions{};

    descriptions[0].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    descriptions[0].raygen.module = module;
    descriptions[0].raygen.entryFunctionName = "__raygen__camera";

    descriptions[1].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    descriptions[1].miss.module = module;
    descriptions[1].miss.entryFunctionName = "__miss__background";
    
    descriptions[2].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    descriptions[2].hitgroup.moduleCH = module;
    descriptions[2].hitgroup.entryFunctionNameCH = "__closesthit__triangle";

    return descriptions;
}

} // namespace

Pipeline::Pipeline(
    const optix_backend::DeviceContext& context, 
    std::span<const char> module_code
) : Pipeline(context, module_code, compile_options())
{}

Pipeline::Pipeline(
    const optix_backend::DeviceContext& context, 
    std::span<const char> module_code,
    const OptixPipelineCompileOptions& options
) : module_(context, module_code, module_options(), options),
    pipeline_(context, program_descriptions(module_.handle()), options, link_options(),
        {.max_traversable_graph_depth = 2})
{}

} // namespace renderer::simple_raytracer::detail
