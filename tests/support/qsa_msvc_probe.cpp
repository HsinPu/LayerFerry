// Build-only selector probe; not linked into LayerFerry.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include <fcntl.h>
#include <io.h>

struct Group { float value; uint16_t id; };
int main() {
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
    for (;;) {
        std::array<uint32_t, 2> head{};
        std::cin.read(reinterpret_cast<char*>(head.data()), sizeof(head));
        if (std::cin.eof() && !std::cin.gcount()) return std::cout ? 0 : 3;
        auto n = head[0], width = head[1];
        if (!std::cin || n > width || width > 1056) return 2;
        std::vector<Group> groups;
        for (uint32_t i = 0; i < width; ++i) {
            float score;
            if (!std::cin.read(reinterpret_cast<char*>(&score), sizeof(score)) || (i < n ? !std::isfinite(score) : score != -INFINITY)) return 2;
            groups.push_back({score, static_cast<uint16_t>(i)});
        }
        auto count = std::min(n, 512u);
        if (n > count) {
            std::nth_element(groups.begin(), groups.begin() + count - 1, groups.end(), [](auto a, auto b) { return a.value > b.value; });
        }
        groups.resize(count);
        std::sort(groups.begin(), groups.end(), [](auto a, auto b) { return a.id < b.id; });
        for (auto v : groups) std::cout.write(reinterpret_cast<char*>(&v.id), sizeof(v.id));
    }
}