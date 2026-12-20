#pragma once

#include <renderer/texture/upload_texture.hpp>
#include <cuda_driver_wrapper/texture_object.hpp>

#include <array>
#include <filesystem>
#include <map>
#include <memory>
#include <tuple>

namespace renderer::texture
{
// 色はファイルの指定を優先する．法線や粗さなどの数値データには色変換を適用しない
enum class Usage { color, data };

struct TextureView
{
    CUtexObject handle{};
    unsigned int channels{};
    bool signed_normalized{}; // BC4 / BC5 SNORM
};

// 一つの CUDA context を借用する．全 launch が終了してからキャッシュを破棄する
// 初期化時に呼び出し側のスレッドで読み込み，GPU 上の画像とサンプラだけを保持する
class TextureCache final
{
public:
    explicit TextureCache(CUcontext context) : context_(context) {}

    // 戻り値はこのキャッシュが所有する TextureObject の借用ハンドル
    [[nodiscard]] TextureView load(const std::filesystem::path& path, Usage usage);

    // 異なる 2 画像のスカラー成分を精度・解像度を保てる場合のみ RG にまとめる．
    // ハンドルが一致すれば R が x，G が y．別々なら指定した元のチャネルを使う．
    [[nodiscard]] std::array<TextureView, 2> load_data_pair(
        const std::filesystem::path& x, unsigned int x_channel,
        const std::filesystem::path& y, unsigned int y_channel);

private:
    struct Entry
    {
        // 逆順に破棄するため，配列を TextureObject より先に宣言する
        cuda_driver_wrapper::MipmappedArray2D array;
        // ハードウェア sRGB デコードが使えない 16 bit PNG の色用途のみ別の表現を持つ
        std::unique_ptr<cuda_driver_wrapper::MipmappedArray2D> linearized16;
        cuda_driver_wrapper::TextureObject linear;
        cuda_driver_wrapper::TextureObject srgb;
        bool color_is_srgb = false;
    };

    using PairKey = std::tuple<std::filesystem::path, unsigned int, std::filesystem::path, unsigned int>;

    TextureView load_impl(const std::filesystem::path& key, Usage usage, TextureImage image);

    CUcontext context_;
    std::map<std::filesystem::path, Entry> entries_;
    std::map<PairKey, Entry> pairs_;
};
} // namespace renderer::texture