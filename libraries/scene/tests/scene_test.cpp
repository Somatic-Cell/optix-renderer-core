#include <renderer/scene/scene.hpp>

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace
{
using renderer::scene::Scene;

Scene make_scene()
{
    Scene result;
    result.geometry.meshes.push_back({
        .positions = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}},
        .triangles = {{0, 1, 2}},
        .normals = {{0, 0, 1}, {0, 0, 1}, {0, 0, 1}},
        .texcoords = {{0, 0}, {1, 0}, {0, 1}}});
    result.geometry.instances.push_back({.mesh_index = 0});
    return result;
}

template<class Change>
void expect_invalid(Change change, std::string_view expected)
{
    auto scene = make_scene();
    change(scene);
    try
    {
        renderer::scene::validate_scene(scene);
    }
    catch (const std::invalid_argument& error)
    {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos) return;
        throw std::runtime_error("検証エラーが対象の項目を示していません");
    }
    throw std::runtime_error("不正なシーンを受け入れています");
}
} // namespace

int main()
{
    try
    {
        renderer::scene::validate_scene(make_scene());
        expect_invalid([](Scene& s) { s.geometry.instances[0].mesh_index = 5; }, "instances[0]");
        expect_invalid([](Scene& s) { s.geometry.instances[0].material_index = 5; }, "instances[0]");
        expect_invalid([](Scene& s) { s.geometry.meshes[0].triangles[0][1] = 5; }, "meshes[0]");
        expect_invalid([](Scene& s) { s.geometry.meshes[0].normals.pop_back(); }, "attribute count");
        expect_invalid([](Scene& s) { s.geometry.meshes[0].texcoords[0].x = std::numeric_limits<float>::infinity(); },
            "not finite");
        expect_invalid([](Scene& s) { s.geometry.instances[0].object_to_world.linear = {}; }, "transform");
        auto unsupported = make_scene();
        unsupported.materials[0].requires_override = true;
        unsupported.materials[0].import_diagnostic = "textures";
        // 使用しない元材質の shading 制約は，構造検証の責任に含めない．
        unsupported.materials[0].reflectance.x = 2.0f;
        unsupported.materials[0].emission.x = -1.0f;
        renderer::scene::validate_scene(unsupported);
    }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
