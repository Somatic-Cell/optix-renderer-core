#pragma once

#include <renderer/image_export/export_settings.hpp>
#include <renderer/image_export/rgb8_export_job.hpp>
#include <renderer/image_processing/output_transform.hpp>
#include <renderer/gpu/image_readback.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <filesystem>
#include <ostream>
#include <stdexcept>

namespace renderer::app_support
{

// 起動直後のセッションで 1 枚描き，出力変換とファイルへの書き込みが完了するまで待つ
template<class Session>
void render_cli_image(Session& session, const std::filesystem::path& output_module,
    const image_export::ExportSettings& output, std::ostream& log)
{
    cuda_driver_wrapper::Stream stream(session.context());
    if (!session.try_advance()) throw std::logic_error("First render has no free slot");
    auto frame = session.take_latest_image();
    if (!frame) throw std::logic_error("Submitted render has no image");

    const auto image = frame->image();
    image_export::validate_export_request(output, image.width, image.height);
    if (!output.path.parent_path().empty())
        std::filesystem::create_directories(output.path.parent_path());
    if (output.format == image_export::ImageFileFormat::png)
    {
        image_processing::OutputTransform transform(session.context(), output_module);
        image_export::RGB8ExportJob job(transform, stream, image.width, image.height);
        job.submit(image, frame->completion_event(), output.transform);
        job.wait();
        image_export::write_export_image(output, job.view());
    }
    else if (output.format == image_export::ImageFileFormat::exr)
    {
        gpu::RGB32fReadback readback(stream, image.width, image.height);
        readback.submit(image, frame->completion_event());
        readback.wait();
        image_export::write_export_image(output, readback.view());
    }
    else throw std::invalid_argument("Unsupported image file format");
    log << "Saved: " << std::filesystem::absolute(output.path) << " ("
        << image.width << " x " << image.height
        << (output.format == image_export::ImageFileFormat::png ? ", RGB8" : ", linear RGB32f") << ")\n";
}

} // namespace renderer::app_support

