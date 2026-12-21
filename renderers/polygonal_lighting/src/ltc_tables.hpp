#pragma once

#include <cuda_driver_wrapper/array_2d.hpp>
#include <cuda_driver_wrapper/texture_object.hpp>

namespace renderer::polygonal_lighting::detail
{
// セッションが所有し，シェーダには参照用のハンドルだけを渡す．
class LtcTables final
{
public:
    explicit LtcTables(CUcontext context);

    LtcTables(const LtcTables&) = delete;
    LtcTables& operator=(const LtcTables&) = delete;

    [[nodiscard]] CUtexObject matrix() const noexcept { return matrix_.handle(); }
    [[nodiscard]] CUtexObject amplitude() const noexcept { return amplitude_.handle(); }

private:
    // 借用している texture object を先に破棄する．
    cuda_driver_wrapper::Array2D matrix_data_;
    cuda_driver_wrapper::Array2D amplitude_data_;
    cuda_driver_wrapper::TextureObject matrix_;
    cuda_driver_wrapper::TextureObject amplitude_;
};
} // namespace renderer::polygonal_lighting::detail