#pragma once

#include <renderer/optix_backend/error.hpp>
#include <renderer/optix_backend/triangle_pipeline.hpp>

#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_memory.hpp>
#include <cuda_driver_wrapper/stream.hpp>
#include <optix_stubs.h>

#include <cstddef>

namespace renderer::optix_backend
{
// シェーダの選択に必要なヘッダだけを転送する．形状や材質は別の表で共有する．
class TriangleShaderBindingTable final
{
public:
    // 初期化中に一度呼ぶ．hitgroup の順序は TrianglePipelinePrograms と同じ．
    void upload(const TrianglePipeline& pipeline, const cuda_driver_wrapper::Stream& stream)
    {
        constexpr std::size_t stride = OPTIX_SBT_RECORD_HEADER_SIZE;
        static_assert(stride % OPTIX_SBT_RECORD_ALIGNMENT == 0);
        const auto count = pipeline.hitgroup_count();
        const auto bytes = (2 + count) * stride;
        device_ = cuda_driver_wrapper::DeviceBuffer(stream.context(), bytes);
        upload_ = cuda_driver_wrapper::PinnedHostBuffer(stream.context(), bytes);
        auto* dest = upload_.bytes().data();
        check_optix(optixSbtRecordPackHeader(pipeline.raygen_program(), dest), "pack raygen SBT header");
        check_optix(optixSbtRecordPackHeader(pipeline.miss_program(), dest + stride), "pack miss SBT header");
        for (std::size_t i = 0; i < count; ++i)
            check_optix(optixSbtRecordPackHeader(pipeline.hitgroup_program(i), dest + (2 + i) * stride),
                "pack hitgroup SBT header");

        table_.raygenRecord = device_.device_ptr();
        table_.missRecordBase = device_.device_ptr() + stride;
        table_.missRecordStrideInBytes = stride;
        table_.missRecordCount = 1;
        table_.hitgroupRecordBase = device_.device_ptr() + 2 * stride;
        table_.hitgroupRecordStrideInBytes = stride;
        table_.hitgroupRecordCount = static_cast<unsigned int>(count);
        cuda_driver_wrapper::copy_host_to_device_async(device_.view(), upload_.view(), stream);
    }

    // 所有者が初期化の完了を確認してから呼ぶ．
    void release_upload() { upload_.close(); }
    [[nodiscard]] const OptixShaderBindingTable& table() const noexcept { return table_; }

private:
    cuda_driver_wrapper::DeviceBuffer device_;
    cuda_driver_wrapper::PinnedHostBuffer upload_;
    OptixShaderBindingTable table_{};
};
} // namespace renderer::optix_backend
