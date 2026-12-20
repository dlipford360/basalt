// src/kernels/cuda/window_gemm_nvfp4_wide.cu - the wide NVFP4 window products (window_gemm.cuh): TMA-staged blocks for
// Blackwell (sm_90 and up). Kept in their own file so the cp.async NVFP4 kernels beside it compile for Ada (sm_89) too,
// where gemm() runs those instead.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

// every window: RS_W rows a block, MW_W row tiles a warp, so a warp's activation loads serve MW_W tiles of weights (the
// loads, not the products, set a card's power at these widths), the weights staged by tensor copies; past 16 rows two
// warps split a tile's columns; the same sums in the same order
constexpr int RS_W = 128, MW_W = 2, RS_WG = 64;
const Kernel& nvfp4_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, true>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 2, true>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, true>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

// a SwiGLU pair: 64-row blocks of both matrices, each 128-row scale line read by two blocks
const Kernel& nvfp4_swiglu_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 1, true>(),
                        k4 = make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 2, true>(),
                        k8 = make_kernel<F, RS_WG, 2, CH, ST, 4, MW_W, 2, true>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
