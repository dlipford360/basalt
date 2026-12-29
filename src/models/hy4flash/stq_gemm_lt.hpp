// src/models/hy4flash/stq_gemm_lt.hpp - pinned zero-workspace cuBLASLt FP16->FP32 GEMM for STQ prompt experts.
#pragma once

#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace basalt::models::hy4flash {

/// Runs Y[M, N] (FP32, ld=M) = W[K, M]^T (FP16, ld=K) . X[K, N] (FP16, ld=K) on `lt` with zero workspace and
/// split-K = 1. When `peer_device >= 0` and both cards accept a shared algorithm, algorithms are selected once per
/// width bucket from both cards' heuristics (all sharing the shape's reference algoId, split-K = 1, reduction = NONE,
/// workspace = 0) and checked on both cards, so rows moving between cards keep the same reduction order regardless of
/// SM count or default cuBLAS workspace state. When no shared algorithm exists, each card selects from its own
/// heuristics, and `dev` chooses that card's shape.
bool stq_lt_gemm_f16(cublasLtHandle_t lt, int dev, int ref_device, int peer_device, int M, int N, int K,
                     const uint16_t* W, const uint16_t* X, float* Y, cudaStream_t stream);

}  // namespace basalt::models::hy4flash
