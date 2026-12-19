#include <renderer/config_io/json_fields.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
void require(bool condition, const char* message)
{
    if (!condition) throw std::runtime_error(message);
}

template<class F>
void rejects_at(F operation, const char* index)
{
    try { operation(); }
    catch (const std::invalid_argument& error)
    {
        require(std::string(error.what()).find(index) != std::string::npos,
            "Array diagnostic lost the failing element index");
        return;
    }
    throw std::runtime_error("Invalid array was accepted");
}

void check()
{
    using nlohmann::json;
    const renderer::config_io::JsonArrayCodec codec;
    std::vector<std::uint32_t> values{7};
    codec.read(json::array({1, 2, 3}), values);
    require(values == std::vector<std::uint32_t>{1, 2, 3}, "Array decoding changed its elements");
    require(codec.write(values) == json::array({1, 2, 3}), "Array roundtrip failed");
    rejects_at([&] { codec.read(json::array({4, -1}), values); }, "[1]");
    require(values == std::vector<std::uint32_t>{1, 2, 3}, "Failed decode changed the destination");

    // nlohmann::json の変換例外も，独自 codec の例外と同じ形で位置を伝える．
    std::vector<std::string> names{"old"};
    rejects_at([&] { codec.read(json::array({"valid", 2}), names); }, "[1]");
    require(names == std::vector<std::string>{"old"}, "JSON exception changed the destination");
    rejects_at([&] {
        static_cast<void>(codec.write(std::vector<float>{1, (std::numeric_limits<float>::infinity)()}));
    }, "[1]");
    codec.read(json::array(), values);
    require(values.empty() && codec.write(values) == json::array(), "Empty array did not roundtrip");
}
} // namespace

int main()
{
    try { check(); }
    catch (const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
