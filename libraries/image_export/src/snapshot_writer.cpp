#include <renderer/image_export/snapshot_writer.hpp>
#include <renderer/image_export/export_settings.hpp>
#include <renderer/image_export/rgb8_export_job.hpp>
#include <renderer/image_io/png_writer.hpp>
#include <renderer/image_io/exr_writer.hpp>
#include <renderer/gpu/image_readback.hpp>
#include <renderer/image_processing/output_transform.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <chrono>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <utility>

namespace renderer::image_export
{
namespace
{
namespace fs = std::filesystem;

// A result may be the last owner of the CUDA context. Retain it separately:
// the pixel lease can then be released as soon as the readback completes.
struct SaveRequest
{
    std::shared_ptr<const void> context_lifetime;
    std::shared_ptr<const image_processing::OutputTransform> transform;
    std::optional<gpu::SubmittedRGB32fImage> frame;
    ExportSettings output;
};

fs::path save_png(SaveRequest request)
{
    const auto input = request.frame->image();
    // The stream and the one-shot job are used only by this save worker.
    cuda_driver_wrapper::Stream stream(input.memory.context);
    RGB8ExportJob job(*request.transform, stream, input.width, input.height);
    job.submit(input, request.frame->completion_event(), request.output.transform);
    job.wait();
    request.frame.reset(); // Encoding and file I/O no longer need the renderer slot.
    fs::create_directories(request.output.path.parent_path());
    return image_io::write_new_png(request.output.path, job.view());
} // job dies before stream, and both before the owners, including on exceptions.

fs::path save_exr(SaveRequest request)
{
    const auto input = request.frame->image();
    cuda_driver_wrapper::Stream stream(input.memory.context);
    gpu::RGB32fReadback readback(stream, input.width, input.height);
    readback.submit(input, request.frame->completion_event());
    readback.wait();
    request.frame.reset();
    fs::create_directories(request.output.path.parent_path());
    return image_io::write_new_exr(request.output.path, readback.view());
}

ImageFileFormat format_from_path(const fs::path& path)
{
    auto ext = path.extension().u8string();
    for (auto& c : ext)
        if (c >= u8'A' && c <= u8'Z') c = static_cast<char8_t>(c + (u8'a' - u8'A'));
    if (ext == u8".png") return ImageFileFormat::png;
    if (ext == u8".exr") return ImageFileFormat::exr;
    throw std::invalid_argument("Snapshot filename must end in .png or .exr");
}
} // namespace

bool SnapshotWriter::try_submit(
    gpu::SubmittedRGB32fImage image,
    std::shared_ptr<const image_processing::OutputTransform> transform,
    image_processing::OutputTransformSettings settings,
    std::filesystem::path requested_path)
{
    if (pending()) return false;
    const auto input = image.image();
    if (!image.context_lifetime() || !transform || transform.use_count() == 0
        || transform->context() != input.memory.context)
        throw std::invalid_argument("Snapshot requires an owned image and transform in the same CUDA context");
    const auto format = format_from_path(requested_path);
    ExportSettings output{std::move(requested_path), format, settings};
    validate_export_request(output, input.width, input.height);
    output.path = std::filesystem::absolute(output.path);
    result_ = std::async(std::launch::async, format == ImageFileFormat::png ? save_png : save_exr, SaveRequest{
        image.context_lifetime(), std::move(transform), std::move(image), std::move(output)});
    return true;
}

std::optional<std::filesystem::path> SnapshotWriter::poll()
{
    if (!pending() || result_.wait_for(std::chrono::seconds(0)) != std::future_status::ready)
        return std::nullopt;
    return result_.get();
}

SnapshotWriter::~SnapshotWriter() noexcept { drain_noexcept(); }

void SnapshotWriter::drain_noexcept() noexcept
{
    if (!pending()) return;
    try { static_cast<void>(result_.get()); }
    catch (const std::exception& error) { std::fprintf(stderr, "[snapshot save cleanup]  %s\n", error.what()); }
    catch (...) { std::fputs("[snapshot save cleanup] unknown failure\n", stderr); }
}

} // namespace renderer::image_export