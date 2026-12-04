#include <renderer/gpu/render_session_resources.hpp>
#include <renderer/gpu/output_frame_pool.hpp>

#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/event.hpp>
#include <cuda_driver_wrapper/pinned_host_buffer.hpp>
#include <cuda_driver_wrapper/pinned_host_memory.hpp>

#include <cstdio>
#include <exception>
#include <stdexcept>
#include <vector>


namespace renderer::gpu
{
namespace cuda = cuda_driver_wrapper;
namespace 
{

std::shared_ptr<cuda::RetainPrimaryContext> retain(CUdevice device)
{
    cuda::initialize_driver();
    return std::make_shared<cuda::RetainPrimaryContext>(device);
}

struct ParameterSlot
{
    cuda::DeviceBuffer parameters;
    cuda::PinnedHostBuffer upload;
    bool dirty = true;

    explicit ParameterSlot(CUcontext context, std::size_t bytes)
    :   parameters(context, bytes), 
        upload(context, bytes)
    {}
};

} // namespace 

struct RenderSessionResources::Impl
{
    std::shared_ptr<cuda::RetainPrimaryContext> context_;
    cuda::Stream                                stream_;
    cuda::Event                                 initialized_;
    OutputFramePool                             frames_;
    std::vector<ParameterSlot>                  parameters_;
    Statistics                                  statistics_{};

    bool diagnose_unwritten_pixels_;
    bool pending_       = false;
    bool failed_        = false;
    bool setup_retired_ = false;

    Impl(
        CUdevice device,
        ImageExtent extent,
        std::uint32_t frame_slots,
        std::size_t parameter_bytes,
        bool diagnose
    ) : context_(retain(device)),
        stream_(context_->handle()),
        initialized_(context_->handle(), static_cast<unsigned int>(CU_EVENT_DISABLE_TIMING) | static_cast<unsigned int>(CU_EVENT_BLOCKING_SYNC)),
        frames_(context_, stream_, extent, frame_slots),
        diagnose_unwritten_pixels_(diagnose)
    {
        parameters_.reserve(frame_slots);
        for(std::uint32_t i = 0; i < frame_slots; ++i)
        {
            parameters_.emplace_back(context_->handle(), parameter_bytes);
        }
        statistics_.frame_allocations = frame_slots;
    } 
};

RenderSessionResources::RenderSessionResources(
    CUdevice device, 
    ImageExtent extent, 
    std::uint32_t frame_slots,
    std::size_t parameter_bytes,
    bool diagnose_unwritten_pixels 
) : impl_(std::make_unique<Impl>(device, extent, frame_slots, parameter_bytes, diagnose_unwritten_pixels))
{}

RenderSessionResources::~RenderSessionResources() noexcept { drain_noexcept(); }

CUcontext RenderSessionResources::context() const noexcept
{
    return impl_->context_->handle();
}

std::shared_ptr<const void> RenderSessionResources::context_lifetime() const
{
    return impl_->context_;
}

cuda_driver_wrapper::Stream& RenderSessionResources::stream() noexcept
{
    return impl_->stream_;
}

void RenderSessionResources::initialize(const std::function<void()>& submit)
{
    try
    {
        // callback が GPU 処理を一部だけ投入して失敗する場合も，後始末ではストリームを待つ．
        impl_->pending_ = true;
        cuda::ScopedCurrentContext current(context());
        submit();
        cuda::record_event(impl_->initialized_, impl_->stream_);
        current.restore();
    }
    catch (...)
    {
        impl_->failed_ = true;
        drain_noexcept();
        throw;
    }
}

task_execution::MaintenanceStatus RenderSessionResources::collect(const std::function<void()>& retire)
{
    require_usable();
    try
    {
        impl_->frames_.check_error();
        if (impl_->setup_retired_) return task_execution::MaintenanceStatus::idle;
        if (!cuda::is_event_ready(impl_->initialized_)) return task_execution::MaintenanceStatus::pending;
        retire();
        impl_->setup_retired_ = true;
        return task_execution::MaintenanceStatus::idle;
    }
    catch (...)
    {
        impl_->failed_ = true;
        throw;
    }
}

bool RenderSessionResources::try_submit(
    const std::function<void(DeviceRGB32fImageView, std::span<std::byte>)>& prepare,
    const std::function<void(cuda_driver_wrapper::ConstDeviceMemoryView)>& submit)
{
    require_usable();
    try
    {
        const bool submitted = impl_->frames_.try_submit([&](std::size_t index, DeviceRGB32fImageView image)
        {
            impl_->pending_ = true;
            cuda::ScopedCurrentContext current(context());
            auto& slot = impl_->parameters_[index];
            if (slot.dirty)
            {
                // 出力プールが前回の GPU 処理の完了と画像ハンドルの解放を確認してから呼ぶ．
                // 初回の転送もここで行うため，転送中の pinned バッファを CPU が上書きしない．
                prepare(image, slot.upload.bytes());
                cuda::copy_host_to_device_async(slot.parameters.view(), slot.upload.view(), impl_->stream_);
                slot.dirty = false;
                ++impl_->statistics_.parameter_uploads;
            }
            if (impl_->diagnose_unwritten_pixels_)
            {
                cuda::fill_device_bytes_async(image.memory, 0xff, impl_->stream_);
                ++impl_->statistics_.diagnostic_clears;
            }
            submit(slot.parameters.view());
            current.restore();
        });
        if (submitted) ++impl_->statistics_.frame_submissions;
        return submitted;
    }
    catch (...)
    {
        impl_->failed_ = true;
        throw;
    }
}

void RenderSessionResources::invalidate_parameters()
{
    require_usable();
    for (auto& slot : impl_->parameters_) slot.dirty = true;
}

void RenderSessionResources::require_usable() const
{
    if(impl_->failed_)
    {
        throw std::logic_error("Render session failed; reconstruct it before use");
    }
}

void RenderSessionResources::wait_for_frame_slot(std::stop_token stop)
{
    require_usable();
    try
    {
        impl_->frames_.wait_for_slot(stop);
    }
    catch (...)
    {
        impl_->failed_ = true;
        throw;
    }
}

std::optional<gpu::SubmittedRGB32fImage> RenderSessionResources::take_latest_image()
{
    require_usable();
    try
    {
        return impl_->frames_.take_latest_image();
    }
    catch(...)
    {
        impl_->failed_ = true;
        throw;
    }
    
}
void RenderSessionResources::wait_idle()
{
    if (!impl_->pending_) return;

    try
    {
        if (impl_->failed_)
        {
            // 投入中の失敗では，完了イベントが記録されていない可能性がある
            cuda::synchronize_stream(impl_->stream_);
        }
        else
        {
            if (impl_->statistics_.frame_submissions == 0)
            {
                cuda::synchronize_event(impl_->initialized_);
            }
            impl_->frames_.wait_idle();
        }

        impl_->pending_ = false;
    }
    catch(...)
    {
        impl_->failed_ = true;
        throw;
    }
}

void RenderSessionResources::drain_noexcept() noexcept
{
    try
        {
            wait_idle();
        }
        catch(const std::exception& error)
        {
            std::fprintf(stderr, "[Renderer session cleanup] %s\n", error.what());
        }
        catch(...)
        {
            std::fputs("[Renderer session cleanup] unknown failure\n", stderr);
        }
}
RenderSessionResources::Statistics RenderSessionResources::statistics() const noexcept
{
    return impl_->statistics_;
}

} // namespace renderer::gpu