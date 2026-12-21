#pragma once

#include <renderer/emitter/diffuse_emission.hpp>

#include <cstdint>
#include <type_traits>

namespace renderer::polygonal_lighting
{
// 頂点は全光源で共有する配列に外周順で格納する．内部対角線は解析積分に含めない．
struct PolygonLight
{
    cuda_render_math::vec3f normal{};
    float area{};
    emitter::DiffuseEmission emission{};
    std::uint32_t first{};
    std::uint32_t count{};
    bool rectangle{};
};

struct PolygonVertex
{
    cuda_render_math::vec3f position{};
    // 一般の凸多角形だけが使う．扇形の三角形 (0, i - 1, i) に対応する．
    float cdf{};
    float inverse_pdf{};
};

// 少数光源をフレームごとの launch parameters に値として格納する．
// 更新中にも，既に投入したフレームの頂点・発光輝度は変わらない．
struct PolygonLights
{
    static constexpr unsigned int max_lights = 8;
    static constexpr unsigned int max_vertices = 64;
    PolygonLight lights[max_lights]{};
    PolygonVertex vertices[max_vertices]{};
    std::uint32_t count{};
};
static_assert(std::is_trivially_copyable_v<PolygonLights>);
} // namespace renderer::polygonal_lighting