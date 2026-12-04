#pragma once

#include <renderer/image_export/export_settings.hpp>
#include <renderer/image_export/rgb8_export_job.hpp>
#include <renderer/image_processing/output_transform.hpp>
#include <cuda_driver_wrapper/stream.hpp>

#include <filesystem>
#include <ostream>
#include <stdexcept>

namespace renderer::app_support
{

// 起動直後のセッションで 1 枚描き，出力変換とファイルへの書き込みが完了するまで待つ．
template<class Session>
void render_cli_image(Session& session, const std::filesystem::path& output_module,
    const image_export::ExportSettings& output, std::ostream& log)
{
    cuda_driver_wrapper::Stream stream(session.context());
    image_processing::OutputTransform transform(session.context(), output_module);
    if (!session.try_advance()) throw std::logic_error("First render has no free slot");
    auto frame = session.take_latest_image();
    if (!frame) throw std::logic_error("Submitted render has no image");

    const auto image = frame->image();
    image_export::RGB8ExportJob job(transform, stream, image.width, image.height);
    job.submit(image, frame->completion_event(), output.transform);
    job.wait();
    if (!output.path.parent_path().empty())
        std::filesystem::create_directories(output.path.parent_path());
    image_export::write_export_image(output, job.view());
    log << "Saved: " << std::filesystem::absolute(output.path) << " ("
        << image.width << " x " << image.height
        << ", RGB8, exposure EV: " << output.transform.exposure_ev.value() << ")\n";
}

} // namespace renderer::app_support
