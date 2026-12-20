// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

// the cp.async kernels: their rows and residency set a call's slices. The wide kernels run on Blackwell
// (window_gemm_nvfp4_wide.cu, tensor copies) and, without tensor copies, on Ada and below (below).
const Kernel& nvfp4() {
    static const Kernel k = make_kernel<F, 64, 1, CH, ST, 1, MW>();
    return k;
}

const Kernel& nvfp4_swiglu() {
    static const Kernel k = make_kernel<F, 32, 2, CH, ST, 1, MW>();
    return k;
}

// the wide blocks without tensor copies (Ada, sm_89): the same RS_W / RS_WG blocks as the TMA wide kernels, staged
// with plain cp.async loads instead of tensor copies; the same sums in the same order
constexpr int RS_W = 128, MW_W = 2, RS_WG = 64;
const Kernel& nvfp4_wide_ada(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, false>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, false>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 2, false>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, false>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

// a SwiGLU pair, without tensor copies: 64-row blocks of both matrices, each 128-row scale line read by two blocks
const Kernel& nvfp4_swiglu_wide_ada(int nt) {
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, false>(),
                        k2 = make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 1, false>(),
                        k4 = make_kernel<F, RS_WG, 2, CH, ST, 2, MW_W, 2, false>(),
                        k8 = make_kernel<F, RS_WG, 2, CH, ST, 4, MW_W, 2, false>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

}  // namespace basalt::kernels::wgemm::detail
