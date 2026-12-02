#include <renderer/optix_backend/pipeline.hpp>
#include <renderer/optix_backend/error.hpp>

#include <cuda_driver_wrapper/context.hpp>

#include <optix_stubs.h>
#include <optix_stack_size.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>

namespace renderer::optix_backend
{

namespace
{
const char* creation_operation(OptixProgramGroupKind kind) noexcept
{
    switch(kind)
    {
    case OPTIX_PROGRAM_GROUP_KIND_RAYGEN:       return "optixProgramGroupCreate (raygen)";
    case OPTIX_PROGRAM_GROUP_KIND_MISS:         return "optixProgramGroupCreate (miss)";
    case OPTIX_PROGRAM_GROUP_KIND_HITGROUP:     return "optixProgramGroupCreate (hitgroup)";
    case OPTIX_PROGRAM_GROUP_KIND_EXCEPTION:    return "optixProgramGroupCreate (exception)";
    case OPTIX_PROGRAM_GROUP_KIND_CALLABLES:    return "optixProgramGroupCreate (callables)";
    default: return "optixProgramGroupCreate";
    }
}

} // namespace

Pipeline::Pipeline(
    const DeviceContext& context,
    std::span<const OptixProgramGroupDesc>  descriptions,
    const OptixPipelineCompileOptions&      compile_options,
    const OptixPipelineLinkOptions&         link_options,
    const PipelineStackDepths&              stack_depths,
    const OptixProgramGroupOptions&         group_options
) : cuda_context_(context.cuda_context())
{
    if(descriptions.empty())
    {
        throw std::invalid_argument("An OptiX pipeline requires program groups");
    }

    if(descriptions.size() > (std::numeric_limits<unsigned int>::max)())
    {
        throw std::length_error("Too many Optix Program groups");
    }
    groups_.resize(descriptions.size(), nullptr);

    cuda_driver_wrapper::ScopedCurrentContext current(cuda_context_);

    try
    {
        std::array<char, 8192> log{};
        for(std::size_t index = 0; index < descriptions.size(); ++index)
        {
            log.fill('\0');
            std::size_t log_size = log.size();
            const OptixResult result = optixProgramGroupCreate(
                context.handle(),
                &descriptions[index],
                1,
                &group_options,
                log.data(),
                &log_size,
                &groups_[index]
            );

            check_optix_log(
                result,
                creation_operation(descriptions[index].kind),
                log,
                log_size
            );
        }

        log.fill('\0');
        std::size_t log_size = log.size();
        
        const OptixResult result = optixPipelineCreate(
            context.handle(),
            &compile_options,
            &link_options,
            groups_.data(),
            static_cast<unsigned int>(groups_.size()),
            log.data(),
            &log_size,
            &pipeline_
        );

        check_optix_log(
            result,
            "optixPipelineCreate",
            log,
            log_size
        );

        OptixStackSizes stack_sizes{};
        for(OptixProgramGroup group : groups_)
        {
            check_optix(
            optixUtilAccumulateStackSizes(group, &stack_sizes, pipeline_),
                "optixUtilAccumulateStackSizes"
            );
        }

        unsigned int direct_from_traversal = 0;
        unsigned int direct_from_state = 0;
        unsigned int continuation = 0;

        check_optix(
            optixUtilComputeStackSizes(
                &stack_sizes,
                link_options.maxTraceDepth,
                stack_depths.max_continuation_callable_depth,
                stack_depths.max_direct_callable_depth,
                &direct_from_traversal,
                &direct_from_state,
                &continuation
            ),
            "OptixUtilComputeStackSizes"
        );

        check_optix(
            optixPipelineSetStackSize(
                pipeline_,
                direct_from_traversal,
                direct_from_state,
                continuation,
                stack_depths.max_traversable_graph_depth
            ),
            "optixPipelineSetStackSize"
        );

        current.restore();
    }
    catch(...)
    {
        close_noexcept();
        throw;
    }
}

Pipeline::~Pipeline() noexcept
{
    close_noexcept();
}

OptixProgramGroup Pipeline::program_group(std::size_t index) const
{
    return groups_.at(index);
}

void Pipeline::close_noexcept() noexcept
{
    if(
        pipeline_ == nullptr 
        && std::all_of(
            groups_.begin(), 
            groups_.end(), 
            [](OptixProgramGroup group) {return group == nullptr; }
        ))
    {
        return;
    }

    try
    {
        cuda_driver_wrapper::ScopedCurrentContext current(cuda_context_);
        if(pipeline_ != nullptr)
        {
            report_optix_cleanup(
                optixPipelineDestroy(
                    std::exchange(pipeline_, nullptr)
                ),
                "optixPipelineDestroy"
            );
        }

        for(auto group = groups_.rbegin(); group != groups_.rend(); ++group)
        {
            if(*group != nullptr)
            {
                report_optix_cleanup(
                    optixProgramGroupDestroy(
                        std::exchange(*group, nullptr)
                    ),
                    "optixProgramGroupDestroy"
                );
            }
        }

        current.restore();
    }
    catch(const std::exception& error)
    {
        std::fprintf(stderr, "[Optix pipeline cleanup] %s\n", error.what());
    }
    catch(...)
    {
        std::fputs("[Optix pipeline cleanup] unknown failure\n", stderr);
    }
}


} // namespace renderer::optix_backend