// src/models/hy4flash/places.cpp - see places.hpp.
#include "models/hy4flash/places.hpp"

#include "models/hy4flash/pack.hpp"

namespace basalt::models::hy4flash {

adapter::Places adapter_places(const Geometry& g) {
    using adapter::Place;
    adapter::Places p;
    p.archs = {"hy4flash", "hy_v4_flash"};
    p.list.resize((size_t) g.n_layers);
    for (int l = 0; l < g.n_layers; ++l) {
        Place& s = p.list[(size_t) residual_place(l)];
        s.kind = Place::Kind::Residual;
        s.layer = l;
        s.in = s.out = g.n_embd;
    }
    return p;
}

}  // namespace basalt::models::hy4flash
