#pragma once

#include <renderer/optix_backend/error.hpp>
#include <renderer/optix_backend/triangle_pipeline.hpp>

#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_memory.hpp>
#include <cuda_driver_wrapper/stream.hpp>
#include <optix_stubs.h>

#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace renderer::optix_backend
{
// TrianglePipeline 用．全メッシュで同じ hitgroup を使い，メッシュごとに異なるデータを持つ．
class TriangleShaderBindingTable final
{
public:
    // 初期化中に一度呼ぶ．data_at(i) は配置先 i 番目のメッシュの SBT データを返す．
    template<class DataAt>
    void upload(const TrianglePipeline& pipeline, const cuda_driver_wrapper::Stream& stream,
        std::size_t mesh_count, DataAt data_at)
    {
        using HitData = decltype(data_at(std::size_t{}));
        static_assert(std::is_trivially_copyable_v<HitData>);
        struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) Header { char bytes[OPTIX_SBT_RECORD_HEADER_SIZE]; };
        struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) HitRecord { Header header; HitData data; };
        static_assert(offsetof(HitRecord, data) == OPTIX_SBT_RECORD_HEADER_SIZE);
        if (!std::in_range<unsigned int>(mesh_count))
            throw std::length_error("Too many mesh hit records");

        const auto bytes = 2 * sizeof(Header) + mesh_count * sizeof(HitRecord);
        device_ = cuda_driver_wrapper::DeviceBuffer(stream.context(), bytes);
        upload_ = cuda_driver_wrapper::PinnedHostBuffer(stream.context(), bytes);
        auto* dest = upload_.bytes().data();
        check_optix(optixSbtRecordPackHeader(pipeline.raygen_program(), dest), "pack raygen SBT header");
        check_optix(optixSbtRecordPackHeader(pipeline.miss_program(), dest + sizeof(Header)), "pack miss SBT header");
        HitRecord hit{};
        check_optix(optixSbtRecordPackHeader(pipeline.hitgroup_program(), &hit), "pack hitgroup SBT header");
        for (std::size_t i = 0; i < mesh_count; ++i)
        {
            hit.data = data_at(i);
            std::memcpy(dest + 2 * sizeof(Header) + i * sizeof(hit), &hit, sizeof(hit));
        }
        table_.raygenRecord = device_.device_ptr();
        table_.missRecordBase = device_.device_ptr() + sizeof(Header);
        table_.missRecordStrideInBytes = sizeof(Header);
        table_.missRecordCount = 1;
        table_.hitgroupRecordBase = device_.device_ptr() + 2 * sizeof(Header);
        table_.hitgroupRecordStrideInBytes = sizeof(HitRecord);
        table_.hitgroupRecordCount = static_cast<unsigned int>(mesh_count);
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
