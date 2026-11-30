#include <renderer/gpu/output_frame_pool.hpp>

#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_memory.hpp>
#include <cuda_driver_wrapper/event.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <cstddef>
#include <exception>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace
{
namespace cdw = cuda_driver_wrapper;

struct InterruptedSubmission {};

void check_partial_submission()
{
    cdw::initialize_driver();
    auto context = std::make_shared<cdw::RetainPrimaryContext>(cdw::get_device(0));
    cdw::Stream stream(context->handle());
    cdw::Event write_finished(context->handle());

    {
        renderer::gpu::OutputFramePool pool(context, stream, {1, 1}, 1);
        try
        {
            // GPU への書き込みは投入されたが，公開用の完了イベントはまだ記録されていない．
            static_cast<void>(pool.try_submit([&](std::size_t, renderer::gpu::DeviceRGB32fImageView image)
            {
                cdw::fill_device_bytes_async(image.memory, 0, stream);
                cdw::record_event(write_finished, stream);
                throw InterruptedSubmission{};
            }));
            throw std::runtime_error("The producer exception did not reach the caller");
        }
        catch (const InterruptedSubmission&) {}

        bool called_again = false;
        try
        {
            static_cast<void>(pool.try_submit([&](std::size_t, renderer::gpu::DeviceRGB32fImageView)
            {
                called_again = true;
            }));
            throw std::runtime_error("The failed pool accepted another submission attempt");
        }
        catch (const std::logic_error&) {}
        if (called_again)
            throw std::runtime_error("A slot from a failed submission was reused");
    }

    if (!cdw::is_event_ready(write_finished))
        throw std::runtime_error("The pool was destroyed with a pending write");
}
}

int main()
{
    try { check_partial_submission(); }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
