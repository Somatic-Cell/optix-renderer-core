#pragma once

#include <renderer/polygonal_lighting/render_session.hpp>
#include <renderer/gpu/image_readback.hpp>
#include <renderer/image_io/exr_writer.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace renderer::polygonal_lighting
{
// 1 灯 N 標本を 2 等分し，各半分を同じ長さの短いパスに分ける．
inline std::uint32_t eon_batch_size(std::uint32_t n)
{
    if (n < 2 || n % 2 != 0) throw std::invalid_argument("Expected an even EON reference count");
    const auto half = n / 2;
    auto batch = (std::min)(half, 128u);
    while (half % batch != 0) --batch;
    return batch;
}

// 同じセッションのカメラ・一次交差・光源を使い，線形 RGB で比較する．
// 計測ループとは独立．CLI でフレームスロットを 1 個だけ使用する．
inline void compare_eon(RenderSession& session, const std::filesystem::path& output,
    std::uint32_t samples, std::uint32_t batch, std::uint64_t seed)
{
    const auto size = session.extent();
    cuda_driver_wrapper::Stream stream(session.context());
    const auto render = [&](Method method, std::uint32_t passes)
    {
        session.set_method(method);
        for (std::uint32_t pass = 1; pass < passes; ++pass)
        {
            if (!session.try_advance() || !session.take_latest_image())
                throw std::logic_error("Cannot accumulate EON reference");
            session.wait_idle();
        }
        if (!session.try_advance()) throw std::logic_error("Cannot submit comparison image");
        const auto frame = session.take_latest_image();
        if (!frame) throw std::logic_error("Missing comparison image");
        gpu::RGB32fReadback readback(stream, size.width, size.height);
        readback.submit(frame->image(), frame->completion_event());
        readback.wait();
        RGB32fImage result{size.width, size.height, {}};
        result.pixels.resize(static_cast<std::size_t>(size.width) * size.height);
        const auto bytes = readback.view().bytes;
        if (bytes.size() != result.pixels.size() * sizeof(RGB32f))
            throw std::logic_error("Unexpected linear image size");
        std::memcpy(result.pixels.data(), bytes.data(), bytes.size());
        return result;
    };

    if (!output.parent_path().empty()) std::filesystem::create_directories(output.parent_path());
    auto stem = output;
    stem.replace_extension();
    const auto path = [&](const char* suffix) { auto p = stem; p += suffix; return p; };
    const auto half_passes = samples / 2 / batch;
    auto first_half = render(Method::reference, half_passes);
    // 同じ手法への set_method は履歴を保持する．2 回目の読み戻しが全標本の平均．
    const auto reference = render(Method::reference, half_passes);
    if (session.accumulated_samples_per_light() != samples)
        throw std::logic_error("Wrong EON reference sample count");
    image_io::write_exr(path("_reference.exr"), reference);

    double energy = 0;
    for (const auto p : reference.pixels)
        energy += double(p.r) * p.r + double(p.g) * p.g + double(p.b) * p.b;
    if (!(energy > 0 && std::isfinite(energy))) throw std::runtime_error("Empty or nonfinite MC reference");

    std::ofstream csv;
    csv.exceptions(std::ios::failbit | std::ios::badbit);
    csv.open(path("_errors.csv"));
    csv.precision(12);
    csv << "image,mc_samples_per_light,seed,rmse,relative_l2\n";
    const auto error = [&](const char* name, RGB32fImage& image, const char* suffix)
    {
        double sse = 0;
        const auto difference = [&](float x, float y)
        {
            const double delta = static_cast<double>(x) - y;
            sse += delta * delta;
            return static_cast<float>(std::abs(delta));
        };
        for (std::size_t i = 0; i < image.pixels.size(); ++i)
        {
            auto& p = image.pixels[i];
            const auto q = reference.pixels[i];
            p = {difference(p.r, q.r), difference(p.g, q.g), difference(p.b, q.b)};
        }
        if (!std::isfinite(sse)) throw std::runtime_error("Nonfinite comparison image");
        const double rmse = std::sqrt(sse / (3.0 * static_cast<double>(image.pixels.size())));
        const double relative = std::sqrt(sse / energy);
        csv << name << ',' << samples << ',' << seed << ',' << rmse << ',' << relative << '\n';
        std::cout << name << "  RMSE " << rmse << ", relative L2 " << relative << '\n';
        image_io::write_exr(path(suffix), image);
    };
    // A と B は各半分の平均．|A − (A+B)/2| は全標本平均のノイズの目安．
    error("mc_noise", first_half, "_mc_noise.exr");
    for (const auto method : {Method::cltc, Method::cltc_uniform})
    {
        const bool mix = method == Method::cltc_uniform;
        auto image = render(method, 1);
        image_io::write_exr(path(mix ? "_cltc_uniform.exr" : "_cltc.exr"), image);
        error(mix ? "cltc_uniform" : "cltc", image, mix ? "_abs_cltc_uniform.exr" : "_abs_cltc.exr");
    }
    csv.close();
    std::cout << "Saved comparison: " << path("_errors.csv") << '\n';
}
} // namespace renderer::polygonal_lighting