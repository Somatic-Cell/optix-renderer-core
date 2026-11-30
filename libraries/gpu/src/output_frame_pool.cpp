#include <renderer/gpu/output_frame_pool.hpp>

#include <cuda_driver_wrapper/device_buffer.hpp>

#include <condition_variable>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace renderer::gpu
{
namespace cdw = cuda_driver_wrapper;
namespace {

struct FrameStorage
{
    std::shared_ptr<cdw::RetainPrimaryContext> context_;
    cdw::DeviceBuffer pixels_;
    cdw::Event completed_;
    std::uint64_t sequence_ = 0;

    FrameStorage(std::shared_ptr<cdw::RetainPrimaryContext> context, std::size_t bytes)
        :   context_(std::move(context)), 
            pixels_(context_->handle(), bytes),
            completed_(
                context_->handle(), 
                static_cast<unsigned int>(CU_EVENT_DISABLE_TIMING) 
                | static_cast<unsigned int>(CU_EVENT_BLOCKING_SYNC) 
            ) {}
    
    bool gpu_finished() const {return sequence_ == 0 || cdw::is_event_ready(completed_); }
};

class FrameSlotWaiter
{
public:
    void check_error()
    {
        if (!worker_.joinable()) return;
        std::lock_guard lock(mutex_);
        if (error_) std::rethrow_exception(error_);
    }

    void wait(std::span<const std::shared_ptr<FrameStorage>> slots, std::stop_token stop)
    {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, stop, [&]
        {
            if (error_) std::rethrow_exception(error_);
            if(stop.stop_requested()) return true;

            std::shared_ptr<FrameStorage> oldest;
            bool has_unleased_slot = false;
            for(const auto& slot : slots)
            {
                const auto& frame = *slot;
                const bool unleased = slot.use_count() == 1;
                if (unleased) has_unleased_slot = true;
                if(frame.gpu_finished())
                {
                    if(unleased) return true;
                }
                else if(!oldest || frame.sequence_ < oldest->sequence_)
                {
                    oldest = slot;
                }
            }

            // 同じストリームでは投入順に完了する
            // 待機中に別の画像がリリースされる場合もあるので，
            // GPU がまだ使用中のスロットのうち，一番早く完了するイベントを監視
            if (has_unleased_slot && !watching_ && oldest)
            {
                if(!worker_.joinable())
                {
                    worker_ = std::jthread([this](std::stop_token done) { watch_events(done); });
                }

                watching_ = std::move(oldest);
                requested_.notify_one();
            }
            return false;
        });
    }

    void release(std::shared_ptr<FrameStorage>& frame)
    {
        {
            std::lock_guard lock(mutex_);
            frame.reset();
        }
        changed_.notify_one();
    }

private:
    void watch_events(std::stop_token stop)
    {
        std::unique_lock lock(mutex_);
        while (requested_.wait(lock, stop, [this] { return watching_ != nullptr; }))
        {
            const auto& event = watching_->completed_;
            lock.unlock();
            std::exception_ptr error;
            
            try 
            { 
                cdw::synchronize_event(event); 
            }
            catch(...)
            {
                error = std::current_exception();
            }

            lock.lock();
            error_ = error;
            watching_.reset();
            changed_.notify_one();
            if(error_)
            {
                return;
            }
        }
    }

    std::mutex mutex_;
    std::condition_variable_any changed_;
    std::condition_variable_any requested_;

    std::shared_ptr<FrameStorage> watching_;
    std::exception_ptr error_;
    std::jthread worker_;
};

struct FrameLease
{
    std::shared_ptr<FrameStorage> frame;
    std::weak_ptr<FrameSlotWaiter> waiter;

    ~FrameLease()
    {
        if(auto owner = waiter.lock())
        {
            owner->release(frame);
        }
    }
};

} // namespace

struct OutputFramePool::Impl
{
    cdw::Stream& stream_;
    ImageExtent extent_;
    std::size_t stride_;
    std::vector<std::shared_ptr<FrameStorage>> slots_;
    std::shared_ptr<FrameSlotWaiter> waiter_ = std::make_shared<FrameSlotWaiter>();
    std::optional<std::size_t> unpublished_slot_;
    std::uint64_t sequence_ = 0;

    const cdw::Event* pending_event_ = nullptr;
    bool pending_ = false;
    bool failed_ = false;

    Impl(
        const std::shared_ptr<cdw::RetainPrimaryContext>& context, 
        cdw::Stream& stream,
        ImageExtent extent,
        std::uint32_t slot_count
    ) 
    : stream_(stream), extent_(extent), stride_(checked_row_bytes(extent.width, sizeof(RGB32f)))
    {
        if(!context || context.use_count() == 0 || !stream.is_valid() || stream.context() != context->handle())
        {
            throw std::invalid_argument("Output frame pool requires a stream in t hre retained CUDA context");
        }
        if(slot_count == 0)
        {
            throw std::invalid_argument("Fram slot count must be positive");
        } 

        const auto bytes = required_image_bytes(extent.width, extent.height, stride_, sizeof(RGB32f));
        slots_.reserve(slot_count);
        for(std::uint32_t i = 0; i < slot_count; ++i)
        {
            slots_.push_back(std::make_shared<FrameStorage>(context, bytes));
        }
    }

    DeviceRGB32fImageView view(FrameStorage& frame) const
    {
        return {frame.pixels_.view(), extent_.width, extent_.height, stride_};
    }
};

OutputFramePool::OutputFramePool(
    std::shared_ptr<cdw::RetainPrimaryContext> context,
    cdw::Stream& stream,
    ImageExtent extent,
    std::uint32_t slot_count
) : impl_(std::make_unique<Impl>(context, stream, extent, slot_count))
{
}

OutputFramePool::~OutputFramePool() noexcept
{
    try {
        wait_idle(); 
    }
    catch(const std::exception& error)
    {
        std::fprintf(stderr, "[Output frame pool cleanup] %s\n", error.what());
    }
    catch(...)
    {
        std::fputs("[Output frame pool cleanup] unknown failure\n", stderr); 
    }
}

CUdeviceptr OutputFramePool::pixel_address(std::size_t slot) const
{
    return impl_->slots_.at(slot)->pixels_.device_ptr();
}

void OutputFramePool::check_error() const 
{
    try
    {
        impl_->waiter_->check_error();
    }
    catch(...)
    {
        impl_->failed_ = true;
        throw;
    }

    if(impl_->failed_)
    {
        throw std::logic_error("Output frame pool failed; reconstruct it before use");
    }
}

bool OutputFramePool::try_submit(const std::function<void(std::size_t, DeviceRGB32fImageView)>& write)
{
    check_error();
    if(impl_->sequence_ == (std::numeric_limits<std::uint64_t>::max)())
    {
        throw std::overflow_error("Render sequence exhausted");
    }

    for (std::size_t index = 0; index < impl_->slots_.size(); ++index)
    {
        const auto& slot = impl_->slots_[index];
        if(slot.use_count() != 1) continue;

        try
        {
            if (!slot->gpu_finished()) continue;
            impl_->pending_ = true;
            write(index, impl_->view(*slot));
            cdw::record_event(slot->completed_, impl_->stream_);
        }
        catch(...)
        {
            impl_->failed_ = true;
            throw;
        }

        impl_->pending_event_ = &slot->completed_;
        slot->sequence_ = ++impl_->sequence_;
        impl_->unpublished_slot_ = index;
        return true;
    }
    return false;
}

void OutputFramePool::wait_for_slot(std::stop_token stop)
{
    check_error();
    try { impl_->waiter_->wait(impl_->slots_, stop); }
    catch (...) {impl_->failed_ = true; throw; }
}

std::optional<SubmittedRGB32fImage> OutputFramePool::take_latest_image()
{
    check_error();
    if(!impl_->unpublished_slot_) return std::nullopt;
    
    const auto& slot = impl_->slots_[*impl_->unpublished_slot_];
    auto lease = std::make_shared<FrameLease>(slot, impl_->waiter_);
    
    std::optional<SubmittedRGB32fImage> result(
        std::in_place, 
        impl_->view(*slot), lease, std::shared_ptr<const cdw::Event>(lease, &slot->completed_), 
        slot->context_, 
        slot->sequence_
    );

    impl_->unpublished_slot_.reset();
    return result;
}


void OutputFramePool::wait_idle()
{
    if(!impl_->pending_) return;
    std::exception_ptr event_error;
    if (!impl_->failed_)
    {
        try{
            cdw::synchronize_event(*impl_->pending_event_); 
        }
        catch(...)
        {
            impl_->failed_ = true;
            event_error = std::current_exception();
        }
    }

    if(impl_->failed_) cdw::synchronize_stream(impl_->stream_);
    impl_->pending_ = false;
    if(event_error) std::rethrow_exception(event_error);
}

} // namespace renderer::gpu