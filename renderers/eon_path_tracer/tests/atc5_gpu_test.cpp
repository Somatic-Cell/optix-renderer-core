#include "../shared/eon_atc5.h"
#include <cuda_driver_wrapper/context.hpp>
#include <cuda_driver_wrapper/device.hpp>
#include <cuda_driver_wrapper/device_buffer.hpp>
#include <cuda_driver_wrapper/kernel.hpp>
#include <cuda_driver_wrapper/module.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <span>
#include <stdexcept>

int main(int argc, char** argv)
try
{
    namespace cuda = cuda_driver_wrapper;
    if (argc != 2) throw std::invalid_argument("Expected ATC-5 test module");
    cuda::initialize_driver();
    cuda::RetainPrimaryContext context(cuda::get_device(0));
    cuda::ScopedCurrentContext current(context.handle());
    cuda::Stream stream(context.handle());
    cuda::Module module(context.handle(), argv[1]);
    const auto kernel = cuda::get_kernel(module, "atc5_probe");
    using Result = std::array<float, 11>;
    cuda::DeviceBuffer buffer(context.handle(), sizeof(Result));
    auto ptr = buffer.device_ptr();
    const auto probe = [&](float r, eon_atc5::Vec3 wo, float u0 = 0.25f, float u1 = 0.375f)
    {
        void* args[]{&r, &wo, &u0, &u1, &ptr};
        cuda::launch_kernel(kernel, {}, stream, args);
        cuda::synchronize_stream(stream);
        Result v{};
        cuda::copy_device_to_host(std::as_writable_bytes(std::span(v)), buffer.view());
        for (float value : v)
            if (!std::isfinite(value)) throw std::runtime_error("Nonfinite ATC-5 result");
        if (!(v[8] > 0 && v[9] > 0 && std::abs(v[9] - v[10]) <= 1e-5f * v[9]))
            throw std::runtime_error("Invalid ATC-5 sample or inconsistent PDF");
        return v;
    };

    // 引き継ぎ資料の FP32 参照値．方位角を変えても密度は変わらない．
    const float x = std::sqrt(0.96f);
    const auto a = probe(1, {x, 0, 0.2f});
    const auto b = probe(1, {0, x, 0.2f});
    const Result ref{1.04587615f, 1.03869760f, -0.323808104f, 0.610551178f, -0.0417367183f,
        0.998258054f, 0.002346058f, 0.406556278f, 0.913622797f, 0.249820903f, 0.249820933f};
    float error = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i)
        error = (std::max)(error, std::abs(a[i] - ref[i]));
    std::cout << "ATC-5 max absolute difference from FP32 reference: " << error << '\n';
    if (error > 5e-6f || std::abs(b[6] + a[7]) > 5e-6f || std::abs(b[7] - a[6]) > 5e-6f
        || std::abs(b[8] - a[8]) > 5e-6f || std::abs(b[9] - a[9]) > 5e-6f)
        throw std::runtime_error("ATC-5 reference or rotation mismatch");
    const auto normal = probe(1, {0, 0, 1});
    const auto lambert = probe(0, {x, 0, 0.2f});
    if (normal[0] != normal[1] || normal[2] != 0 || normal[3] != 0 || normal[4] != 0
        || std::abs(lambert[9] - lambert[8] * 0.31830988618f) > 5e-6f)
        throw std::runtime_error("ATC-5 normal or Lambert limit mismatch");
    probe(1, {1, 0, 1e-6f}, 0x1.fffffep-1f, 0.5f);
}
catch (const std::exception& e)
{
    std::cerr << e.what() << '\n';
    return 1;
}
