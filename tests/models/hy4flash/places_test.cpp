// tests/models/hy4flash/places_test.cpp - the places an adapter may change in a Hy4-flash model: one residual stream per
// layer, at the index the layer loop looks it up by. No device.
#include "models/hy4flash/pack.hpp"
#include "models/hy4flash/places.hpp"

#include <cstdio>
#include <string>

using namespace basalt::models::hy4flash;

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    Geometry g;
    g.n_layers = 42, g.n_embd = 3072;
    const basalt::adapter::Places p = adapter_places(g);
    check(p.list.size() == 42, "one place per layer");
    bool ok = true;
    for (int l = 0; l < g.n_layers; ++l) {
        const auto& q = p.list[(size_t) residual_place(l)];
        ok = ok && q.layer == l && q.kind == basalt::adapter::Place::Kind::Residual && q.in == 3072 && q.out == 3072 &&
             q.gguf.empty() && q.peft.empty();
    }
    check(ok, "every place is a 3072-wide residual stream with no weight target");
    check(p.archs.size() == 2 && p.archs[0] == "hy4flash" && p.archs[1] == "hy_v4_flash", "the GGUF architecture spellings");
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
