// src/models/hy4flash/places.hpp - what an adapter may change in a Hy4-flash model.
#pragma once

#include "basalt/adapter/adapter.hpp"

namespace basalt::models::hy4flash {

struct Geometry;

/// One place per layer: the residual stream after that layer, over its `kHcMult` hyper-connection streams.
inline int residual_place(int layer) { return layer; }

adapter::Places adapter_places(const Geometry& g);

}  // namespace basalt::models::hy4flash
