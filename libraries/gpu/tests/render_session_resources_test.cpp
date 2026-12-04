#include <renderer/gpu/render_session_resources.hpp>

#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/event.hpp>

#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace
{
namespace cdw = cuda_driver_wrapper;
using renderer::gpu::RenderSessionResources;

struct InterruptedSubmission {};

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

void check_initialization_failure(CUdevice device)
{
    RenderSessionResources resources(device, {1, 1}, 1, sizeof(unsigned int), false);
    cdw::DeviceBuffer scene(resources.context(), 1024);
    cdw::Event completed(resources.context());

    try
    {
        resources.initialize([&]
        {
            cdw::fill_device_bytes_async(scene.view(), 0, resources.stream());
            cdw::record_event(completed, resources.stream());
            throw InterruptedSubmission{};
        });
        throw std::runtime_error("Initialization failure did not reach the caller");
    }
    catch (const InterruptedSubmission&) {}

    // 初期化途中の失敗では，呼び出し元の scene が先に破棄されても GPU が参照しない．
    require(cdw::is_event_ready(completed), "Initialization returned before its GPU work finished");
    bool accepted = false;
    try
    {
        static_cast<void>(resources.try_submit(
            [&](auto, auto) { accepted = true; }, [](auto) {}));
        throw std::runtime_error("Failed initialization accepted a render");
    }
    catch (const std::logic_error&) {}
    require(!accepted, "Failed initialization exposed a parameter slot");
}

void check_submission_failure(CUdevice device)
{
    RenderSessionResources resources(device, {1, 1}, 1, sizeof(unsigned int), false);
    cdw::Event completed(resources.context());
    resources.initialize([] {});

    try
    {
        static_cast<void>(resources.try_submit(
            [](auto, std::span<std::byte> bytes)
            {
                const unsigned int value = 42;
                std::memcpy(bytes.data(), &value, sizeof(value));
            },
            [&](auto)
            {
                cdw::record_event(completed, resources.stream());
                throw InterruptedSubmission{};
            }));
        throw std::runtime_error("Partial render failure did not reach the caller");
    }
    catch (const InterruptedSubmission&) {}

    resources.wait_idle();
    require(cdw::is_event_ready(completed), "Partial render was not drained");
    require(resources.statistics().frame_submissions == 0, "Partial render was counted as complete submission");
    try
    {
        static_cast<void>(resources.take_latest_image());
        throw std::runtime_error("Partial render published an image");
    }
    catch (const std::logic_error&) {}
}

} // namespace

int main()
{
    try
    {
        cdw::initialize_driver();
        const auto device = cdw::get_device(0);
        check_initialization_failure(device);
        check_submission_failure(device);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
