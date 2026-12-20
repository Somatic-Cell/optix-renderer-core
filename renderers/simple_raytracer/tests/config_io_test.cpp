#include <renderer/simple_raytracer/config.hpp>

#include <renderer/app_support/camera_json.hpp>
#include <renderer/config_io/json_document.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace
{

using Json = nlohmann::json;
using renderer::simple_raytracer::RenderConfig;
namespace camera = renderer::camera;
namespace io = renderer::config_io;
int passed = 0;

void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template<class Function>
void test(const char* name, Function function)
{
    try { function(); }
    catch (const std::exception& error)
    {
        throw std::runtime_error(std::string(name) + ": " + error.what());
    }
    ++passed;
    std::cout << "PASS: " << name << '\n';
}

template<class Function>
void rejects(Function function, std::string_view field)
{
    try { function(); }
    catch (const std::invalid_argument& error)
    {
        require(std::string_view(error.what()).find(field) != std::string_view::npos,
            "rejection did not identify the affected field");
        return;
    }
    throw std::runtime_error("invalid input was not rejected");
}

Json defaults()
{
    return Json(RenderConfig{});
}

Json configured_document(bool orthographic)
{
    auto document = defaults();
    document["camera"]["pose"] = {
        {"position", {3.25, 4.0, 5.0}},
        {"target", {-1.0, 2.5, -3.0}},
        {"up", {0.0, 2.0, 0.0}}
    };
    document["camera"]["projection"] = orthographic
        ? Json{{"type", "orthographic"}, {"vertical_extent", 3.5}}
        : Json{{"type", "pinhole"}, {"vertical_fov_degrees", 62.5}};
    return document;
}

Json described_scene()
{
    return {
        {"models", Json::array({
            {{"id", "lamp"}, {"path", "../models/照明 lamp.obj"}},
            {{"id", "floor"}, {"path", "../models/floor.obj"}}})},
        {"instances", Json::array({
            {{"id", "left"}, {"model", "lamp"}, {"translation", {-2.0, 0.0, 0.0}}},
            {{"id", "right"}, {"model", "lamp"}, {"translation", {2.0, 0.0, 0.0}},
                {"material_overrides", {{"panel", "off"}}}},
            {{"id", "floor"}, {"model", "floor"}}})},
        {"materials", Json::array({
            {{"id", "off"}, {"reflectance", {0.8, 0.8, 0.8}}, {"emission", {0.0, 0.0, 0.0}}}})}
    };
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        if (argc != 2)
            throw std::invalid_argument("Usage: renderer_simple_raytracer_config_io_test TEST_DIRECTORY");

        test("both camera models round trip", []
        {
            for (const bool orthographic : {false, true})
            {
                const auto document = configured_document(orthographic);
                const auto config = document.get<RenderConfig>();
                require(std::holds_alternative<camera::Orthographic>(config.camera.projection) == orthographic,
                    "camera model was not applied");
                require(config.camera.pose.position.x == 3.25f && config.camera.pose.target.y == 2.5f,
                    "camera pose was not applied");
                require(Json(config) == document, "camera round trip changed settings");
            }
        });

        test("旧名 model は読み込み時だけ受け付ける", []
        {
            for (const bool orthographic : {false, true})
            {
                auto document = configured_document(orthographic);
                const auto expected = document;
                document["camera"]["model"] = document["camera"]["projection"];
                document["camera"].erase("projection");
                require(Json(document.get<RenderConfig>()) == expected,
                    "旧名から読み込んだカメラが projection として保存されません");

                document["camera"]["projection"] = expected["camera"]["projection"];
                rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "projection");
            }
        });

        test("omitted camera fields use defaults", []
        {
            const auto expected = defaults();
            require(expected["renderer"]["type"] == "simple_raytracer", "renderer tag changed");
            require(expected["output"]["path"] == "simple_raytracer.png", "default output changed");
            require(expected["camera"]["projection"]
                == Json{{"type", "pinhole"}, {"vertical_fov_degrees", 45.0}}, "default camera model changed");
            require(expected["camera"]["pose"] == Json{
                {"position", {0.0, 0.0, 2.0}}, {"target", {0.0, 0.0, 0.0}}, {"up", {0.0, 1.0, 0.0}}},
                "default camera pose changed");
            for (const auto& document : {
                     Json{{"schema_version", 1}},
                     Json{{"schema_version", 1}, {"camera", Json::object()}},
                     Json{{"schema_version", 1}, {"camera", {{"pose", Json::object()}, {"projection", Json::object()}}}}})
            {
                require(Json(document.get<RenderConfig>()) == expected, "omitted fields changed defaults");
            }
            auto document = Json{{"schema_version", 1},
                {"camera", {{"projection", {{"type", "orthographic"}}}}}};
            require(std::get<camera::Orthographic>(document.get<RenderConfig>().camera.projection).vertical_extent == 2.0f,
                "orthographic default extent changed");

            auto previous = configured_document(true).get<RenderConfig>();
            Json{{"schema_version", 1}}.get_to(previous);
            require(Json(previous) == expected, "new document inherited the previous camera");
        });

        test("pose vectors require exactly three numbers", []
        {
            for (const char* field : {"position", "target", "up"})
            {
                for (const auto& invalid : {Json(nullptr), Json::object(), Json("0,1,0"),
                         Json::array(), Json::array({0, 1}), Json::array({0, 1, 0, 0}),
                         Json::array({0, true, 0}), Json::array({0, "1", 0})})
                {
                    auto document = defaults();
                    document["camera"]["pose"][field] = invalid;
                    rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, field);
                }
            }
        });

        test("camera objects and fields are strict", []
        {
            for (const char* path : {"/camera", "/camera/pose", "/camera/projection"})
            {
                for (const auto& invalid : {Json(nullptr), Json::array(), Json(true), Json("pinhole")})
                {
                    auto document = defaults();
                    document[Json::json_pointer(path)] = invalid;
                    rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "camera");
                }
                auto document = defaults();
                document[Json::json_pointer(path)]["unexpected"] = 1;
                rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "unexpected");
            }
            for (const auto& invalid : {Json("thin_lens"), Json(1), Json(false), Json(nullptr)})
            {
                auto document = defaults();
                document["camera"]["projection"]["type"] = invalid;
                rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "type");
            }
            auto pinhole = defaults();
            pinhole["camera"]["projection"]["vertical_extent"] = 2.0;
            rejects([&] { static_cast<void>(pinhole.get<RenderConfig>()); }, "vertical_extent");
            auto orthographic = configured_document(true);
            orthographic["camera"]["projection"]["vertical_fov_degrees"] = 45.0;
            rejects([&] { static_cast<void>(orthographic.get<RenderConfig>()); }, "vertical_fov_degrees");
        });

        test("numeric camera fields accept integers and finite fractions", []
        {
            auto document = defaults();
            document["camera"]["pose"]["position"] = Json::array({-3, 1.25, 4u});
            document["camera"]["projection"]["vertical_fov_degrees"] = 60;
            const auto config = document.get<RenderConfig>();
            require(config.camera.pose.position.x == -3.0f
                && config.camera.pose.position.y == 1.25f && config.camera.pose.position.z == 4.0f,
                "mixed numeric vector was not converted");
            require(std::get<camera::Pinhole>(config.camera.projection).vertical_fov_degrees == 60.0f,
                "integer FOV was not converted");
        });

        test("camera numeric conversion rejects nonnumbers and nonfinite values", []
        {
            const double too_large = static_cast<double>((std::numeric_limits<float>::max)()) * 2.0;
            for (const auto& invalid : {Json("1"), Json(true), Json(nullptr), Json::array(),
                     Json(std::numeric_limits<double>::quiet_NaN()),
                     Json(std::numeric_limits<double>::infinity()), Json(too_large), Json(-too_large)})
            {
                for (const bool orthographic : {false, true})
                {
                    auto document = configured_document(orthographic);
                    const char* field = orthographic ? "vertical_extent" : "vertical_fov_degrees";
                    document["camera"]["projection"][field] = invalid;
                    rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, field);
                }
                auto document = defaults();
                document["camera"]["pose"]["position"][1] = invalid;
                rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "position");
            }
        });

        test("camera conversion failure preserves the original value", []
        {
            auto original = configured_document(true).get<RenderConfig>();
            const Json before = original;
            auto invalid = configured_document(false);
            invalid["camera"]["pose"]["position"] = {1.0, 2.0, 3.0};
            invalid["camera"]["projection"]["vertical_extent"] = 2.0;
            rejects([&] { invalid.get_to(original); }, "vertical_extent");
            require(Json(original) == before, "partial camera update escaped into the config");

            // カメラ単独の変換でも，姿勢やモデルの途中更新を呼び出し側に渡さない．
            const renderer::app_support::CameraSettingsCodec codec;
            auto settings = original.camera;
            const auto camera_before = codec.write(settings);
            rejects([&] { codec.read(invalid["camera"], settings); }, "vertical_extent");
            require(codec.write(settings) == camera_before, "camera codec leaked a partial update");
        });

        test("無効なカメラは config の読み込みと書き出しで拒否する", []
        {
            for (const int invalid_case : {0, 1, 2, 3})
            {
                auto document = defaults();
                std::string_view field;
                switch (invalid_case)
                {
                case 0:
                    document["camera"]["projection"]["vertical_fov_degrees"] = 200.0;
                    field = "vertical_fov_degrees";
                    break;
                case 1:
                    document["camera"]["pose"]["target"] = document["camera"]["pose"]["position"];
                    field = "target";
                    break;
                case 2:
                    document["camera"]["pose"]["up"] = {0.0, 0.0, 1.0};
                    field = "up";
                    break;
                default:
                    document["camera"]["projection"] = {{"type", "orthographic"}, {"vertical_extent", 0.0}};
                    field = "vertical_extent";
                    break;
                }

                auto previous = configured_document(true).get<RenderConfig>();
                const Json before = previous;
                rejects([&] { document.get_to(previous); }, field);
                require(Json(previous) == before, "無効なカメラで既存の config が変更されました");

                // Codec は文書の変換を担当し，寸法を含む検証は RenderConfig が担当する．
                auto invalid = RenderConfig{};
                renderer::app_support::CameraSettingsCodec{}.read(document["camera"], invalid.camera);
                rejects([&] { static_cast<void>(Json(invalid)); }, field);
            }
        });

        test("カメラ検証エラーに設定ファイル名を付ける", [&]
        {
            const auto root = std::filesystem::absolute(argv[1]).lexically_normal();
            std::filesystem::create_directories(root);
            const auto path = root / "invalid-camera.json";
            auto document = defaults();
            document["camera"]["projection"]["vertical_fov_degrees"] = 200.0;
            io::save_json_document(path, document);
            rejects([&] { static_cast<void>(renderer::simple_raytracer::load_render_config(path)); },
                "Configuration '");
            rejects([&] { static_cast<void>(renderer::simple_raytracer::load_render_config(path)); },
                "invalid-camera.json");
        });

        test("nonfinite camera values cannot be serialized", []
        {
            auto config = RenderConfig{};
            config.camera.pose.up.y = std::numeric_limits<float>::quiet_NaN();
            rejects([&] { static_cast<void>(Json(config)); }, "up");
            config = {};
            config.camera.projection = camera::Pinhole{std::numeric_limits<float>::infinity()};
            rejects([&] { static_cast<void>(Json(config)); }, "vertical_fov_degrees");
            config.camera.projection = camera::Orthographic{std::numeric_limits<float>::infinity()};
            rejects([&] { static_cast<void>(Json(config)); }, "vertical_extent");
        });

        test("schema is required and renderer identity is checked", []
        {
            auto document = defaults();
            document.erase("schema_version");
            rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "schema_version");
            for (const auto& invalid : {Json(2), Json(1.0), Json(true)})
            {
                document = defaults();
                document["schema_version"] = invalid;
                rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "schema");
            }
            document = defaults();
            document["renderer"]["type"] = "triangle";
            rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "type");
        });

        test("表示方式の既定値と JSON の往復", []
        {
            using renderer::simple_raytracer::Visualization;
            auto document = defaults();
            auto& mode = document["renderer"]["visualization"];
            require(mode == "mesh_id", "Mesh ID が既定の表示方式になっていません");
            const std::array choices{
                std::pair{"mesh_id", Visualization::mesh_id},
                std::pair{"geometric_normal", Visualization::geometric_normal},
                std::pair{"instance_id", Visualization::instance_id},
                std::pair{"material_id", Visualization::material_id},
                std::pair{"shading_normal", Visualization::shading_normal},
                std::pair{"metallic_roughness", Visualization::metallic_roughness},
                std::pair{"direct_lighting", Visualization::direct_lighting}};
            for (const auto& [name, value] : choices)
            {
                mode = name;
                const auto config = document.get<RenderConfig>();
                require(config.renderer.visualization == value && Json(config) == document,
                    "表示方式を読み書きできません");
            }
            mode = "unknown";
            rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "visualization");
            document["renderer"].erase("visualization");
            require(document.get<RenderConfig>().renderer.visualization == Visualization::mesh_id,
                "表示方式を省略した設定で Mesh ID が選択されません");
        });

        test("直接照明の設定と64ビット乱数シードを保持する", []
        {
            auto document = defaults();
            require(document["renderer"]["direct_lighting"]
                == Json{{"light_samples", 64}, {"seed", 1}, {"shadows", true}},
                "直接照明の既定値が異なります");
            document["renderer"]["direct_lighting"] = {
                {"light_samples", 7}, {"seed", (std::numeric_limits<std::uint64_t>::max)()},
                {"shadows", false}};
            const auto config = document.get<RenderConfig>();
            require(config.renderer.direct.light_samples == 7 && !config.renderer.direct.shadows,
                "直接照明の設定が適用されません");
            require(config.renderer.direct.seed == (std::numeric_limits<std::uint64_t>::max)()
                && Json(config) == document, "64ビットシードが変化しました");
            document["renderer"]["direct_lighting"]["seed"] = 0;
            require(document.get<RenderConfig>().renderer.direct.seed == 0,
                "シード0を指定できません");
            document["renderer"].erase("direct_lighting");
            require(Json(document.get<RenderConfig>()) == defaults(),
                "旧設定を読み込んだときの直接照明の既定値が異なります");
        });

        test("無効な直接照明設定は部分更新を残さず拒否する", []
        {
            auto original = configured_document(true).get<RenderConfig>();
            const Json before = original;
            const auto reject_field = [&](const char* field, const Json& invalid)
            {
                auto document = defaults();
                document["renderer"]["direct_lighting"][field] = invalid;
                rejects([&] { document.get_to(original); }, field);
                require(Json(original) == before, "無効な直接照明設定が部分的に適用されました");
            };
            for (const auto& invalid : {Json(-1), Json(1.5), Json(true), Json("2"), Json(nullptr)})
            {
                reject_field("light_samples", invalid);
                reject_field("seed", invalid);
            }
            reject_field("light_samples", 0);
            reject_field("light_samples", std::uint64_t{1} << 32);
            reject_field("seed", 18446744073709551616.0);
            reject_field("shadows", 0);
            reject_field("unexpected", 1);
            auto document = defaults();
            document["renderer"]["direct_lighting"] = nullptr;
            rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "direct_lighting");
            original.renderer.direct.light_samples = 0;
            rejects([&] { static_cast<void>(Json(original)); }, "light_samples");
        });

        test("複数モデルと配置ごとの材質指定を設定から保持する", []
        {
            auto document = configured_document(false);
            document["scene"] = described_scene();
            const auto config = document.get<RenderConfig>();
            require(config.scene.models.size() == 2 && config.scene.instances.size() == 3
                && config.scene.materials.size() == 1,
                "シーンのモデル・配置・材質が保持されません");
            require(config.scene.instances[0].object_to_world.translation.x == -2.0f
                && config.scene.instances[1].material_overrides.at("panel") == "off",
                "配置ごとの変換または材質指定が保持されません");
            const Json canonical = config;
            require(Json(canonical.get<RenderConfig>()) == canonical,
                "シーンの保存と再読み込みで設定が変化しました");
            auto previous = config;
            document["scene"]["models"][0]["paht"] = "typo.obj";
            rejects([&] { document.get_to(previous); }, "scene: models: [0]");
            require(Json(previous) == canonical, "無効なシーンで以前の設定が変更されました");
        });

        test("線形 EXR 出力形式を保持する", []
        {
            auto document = defaults();
            document["output"]["format"] = "exr";
            document["output"]["path"] = "linear.exr";
            const auto config = document.get<RenderConfig>();
            require(config.output.format == renderer::image_export::ImageFileFormat::exr,
                "EXR format was not read");
            require(Json(config)["output"]["format"] == "exr",
                "EXR format was not preserved when written");
            document["output"]["format"] = "unsupported";
            rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "format");
        });

        test("シーンを省略したときは外部モデルを使用しない", []
        {
            RenderConfig config;
            config.scene.models.push_back({"previous", "previous.obj"});
            config.scene.instances.push_back({"previous", "previous", {}, {}});
            Json{{"schema_version", 1}}.get_to(config);
            require(config.scene.models.empty() && config.scene.instances.empty(), "以前のモデル指定が残っています");
            require(!Json(config).at("scene").contains("model_path"), "未指定のモデルが書き出されています");
        });

        test("無効なモデルパスを拒否する", []
        {
            for (const Json& path : {Json(""), Json(nullptr), Json(42), Json(std::string("a\0b", 3))})
            {
                auto document = defaults();
                document["scene"]["model_path"] = path;
                rejects([&] { static_cast<void>(document.get<RenderConfig>()); }, "model_path");
            }
        });

        test("file save as preserves both cameras and relative output targets", [&]
        {
            const auto root = std::filesystem::absolute(argv[1]).lexically_normal();
            std::filesystem::create_directories(root / "original");
            std::filesystem::create_directories(root / "saved" / "nested");
            for (const bool orthographic : {false, true})
            {
                const std::string model = orthographic ? "orthographic" : "pinhole";
                const auto source = root / "original" / (model + ".json");
                const auto destination = root / "saved" / "nested" / (model + ".json");
                auto document = configured_document(orthographic);
                document["output"]["path"] = "../images/" + model + ".png";
                document["scene"]["model_path"] = "../assets/見本 cube.obj";
                io::save_json_document(source, document);
                const auto original = renderer::simple_raytracer::load_render_config(source);
                require(original.output.path == root / "images" / (model + ".png"),
                    "relative output was not resolved against the source config");
                require(original.scene.models.size() == 1
                    && original.scene.models[0].path == root / "assets" / u8"見本 cube.obj",
                    "モデルパスが元の設定ファイルから解決されていません");
                renderer::simple_raytracer::save_render_config(destination, original);
                const auto saved = io::load_json_document(destination);
                require(saved["camera"] == document["camera"], "saving changed the camera");
                require(saved["output"]["path"] == "../../images/" + model + ".png",
                    "save as did not rewrite the relative output path");
                require(!saved["scene"].contains("model_path")
                    && saved["scene"]["models"][0]["path"] == "../../assets/見本 cube.obj",
                    "保存先を基準にモデルパスを書き換えていません");
                const auto restored = renderer::simple_raytracer::load_render_config(destination);
                require(Json(restored) == Json(original), "save as changed the effective configuration");
            }
        });

        test("複数モデルの保存先変更で全パスの参照先を維持する", [&]
        {
            const auto root = std::filesystem::absolute(argv[1]).lexically_normal();
            std::filesystem::create_directories(root / "original");
            std::filesystem::create_directories(root / "saved" / "nested");
            const auto source = root / "original" / "multi-model.json";
            const auto destination = root / "saved" / "nested" / "multi-model.json";
            auto document = configured_document(true);
            document["scene"] = described_scene();
            document["renderer"]["visualization"] = "direct_lighting";
            document["output"]["path"] = "../images/direct.png";
            io::save_json_document(source, document);
            const auto original = renderer::simple_raytracer::load_render_config(source);
            require(original.scene.models[0].path == root / "models" / u8"照明 lamp.obj"
                && original.scene.models[1].path == root / "models" / "floor.obj",
                "複数モデルのパスが設定ファイルから解決されません");
            renderer::simple_raytracer::save_render_config(destination, original);
            const auto saved = io::load_json_document(destination);
            require(saved["scene"]["models"][0]["path"] == "../../models/照明 lamp.obj"
                && saved["scene"]["models"][1]["path"] == "../../models/floor.obj",
                "保存先を基準に全モデルのパスを書き換えていません");
            require(saved["output"]["path"] == "../../images/direct.png",
                "保存先を基準に出力パスを書き換えていません");
            const auto restored = renderer::simple_raytracer::load_render_config(destination);
            require(Json(restored) == Json(original), "保存先の変更で有効な設定が変化しました");
        });

        std::cout << "Simple raytracer config I/O: " << passed << " tests passed\n";
        return 0;
    }
    catch (const std::exception& error)
    {
        std::cerr << "Simple raytracer config I/O test failed: " << error.what() << '\n';
        return 1;
    }
}