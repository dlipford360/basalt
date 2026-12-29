// src/models/hy4flash/stq_gemm_lt.cpp - see stq_gemm_lt.hpp.
#include "models/hy4flash/stq_gemm_lt.hpp"

#include "basalt/core/on_device.hpp"

#include <array>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace basalt::models::hy4flash {
namespace {

constexpr int kFastWidthMax = 2048;
constexpr int kProbeWidths[] = {1, 7, 16, 17, 25, 32, 64, 128, 256, 512, 1024, 2048};
constexpr int kBucketHi[] = {32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 2048};
constexpr size_t kNumBuckets = sizeof(kBucketHi) / sizeof(kBucketHi[0]);

struct BucketEntry {
    bool tried = false;
    bool ok = false;
    cublasLtMatmulAlgo_t algo{};
};

struct WidthEntry {
    bool ready = false;
    bool ok = false;
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    cublasLtMatmulAlgo_t algo{};
};

struct Shape {
    bool tried = false;
    bool ok = false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x M (FP16, ld = K)
    cublasLtMatmulAlgo_t ref_algo{};
    int ref_id = -1;
    std::array<BucketEntry, kNumBuckets> buckets{};
    std::vector<WidthEntry> fast_widths;   // indexed by N in [1, kFastWidthMax]
    std::map<int, WidthEntry> wide_widths;
};

using SharedKey = std::tuple<int, int, int, int>;   // (ref_device, peer_device, M, K)
using DeviceKey = std::tuple<int, int, int>;        // (dev, M, K)

// Up to two devices; `second < 0` means a single device.
struct Devices {
    int first = -1;
    int second = -1;

    int count() const { return second < 0 ? (first >= 0 ? 1 : 0) : 2; }
    int operator[](int i) const { return i == 0 ? first : second; }
};

std::mutex g_mu;
std::map<int, cublasLtHandle_t> g_probe_lt;        // per-device handle used only under g_mu for heuristics/checks
std::map<SharedKey, Shape> g_shared;               // algorithms pinned across both cards
std::map<DeviceKey, Shape> g_dev;                  // per-card algorithms when no shared algorithm exists

cublasLtHandle_t probe_lt_for(int dev) {
    auto it = g_probe_lt.find(dev);
    if (it != g_probe_lt.end()) return it->second;
    const core::OnDevice on(dev);
    cublasLtHandle_t h = nullptr;
    if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) h = nullptr;
    (void) cudaGetLastError();
    g_probe_lt.emplace(dev, h);
    return h;
}

bool algo_is_single_pass_zero_ws(const cublasLtMatmulAlgo_t& algo, size_t ws, int* out_id) {
    if (ws != 0) return false;
    int sk = 0, red = -1, id = -1;
    size_t ret = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof sk, &ret) !=
            CUBLAS_STATUS_SUCCESS ||
        sk != 1)
        return false;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof red, &ret) !=
            CUBLAS_STATUS_SUCCESS ||
        red != (int) CUBLASLT_REDUCTION_SCHEME_NONE)
        return false;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, CUBLASLT_ALGO_CONFIG_ID, &id, sizeof id, &ret) !=
        CUBLAS_STATUS_SUCCESS)
        return false;
    if (out_id) *out_id = id;
    return true;
}

bool check_algo_on_dev(int dev, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
                       cublasLtMatrixLayout_t c, const cublasLtMatmulAlgo_t& algo) {
    cublasLtHandle_t h = probe_lt_for(dev);
    if (!h) return false;
    const core::OnDevice on(dev);
    cublasLtMatmulHeuristicResult_t chk{};
    const bool ok = cublasLtMatmulAlgoCheck(h, op, a, b, c, c, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize == 0;
    (void) cudaGetLastError();
    return ok;
}

bool check_algo_on_devs(const Devices& devs, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a,
                        cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c, const cublasLtMatmulAlgo_t& algo) {
    for (int i = 0; i < devs.count(); ++i)
        if (!check_algo_on_dev(devs[i], op, a, b, c, algo)) return false;
    return true;
}

bool check_algo_at_width(const Devices& devs, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a, int M, int N, int K,
                         const cublasLtMatmulAlgo_t& algo) {
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    bool ok = cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) M, (uint64_t) N, M) == CUBLAS_STATUS_SUCCESS &&
              check_algo_on_devs(devs, op, a, b, c, algo);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    return ok;
}

// Calls `fn` with each zero-workspace heuristic candidate from `devs`, in order, stopping when `fn` returns true.
template <typename Fn>
void for_each_heuristic(const Devices& devs, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a,
                        cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c, Fn fn) {
    cublasLtMatmulPreference_t pref = nullptr;
    const size_t ws0 = 0;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws0, sizeof ws0);
    for (int i = 0; i < devs.count(); ++i) {
        const core::OnDevice on(devs[i]);
        cublasLtHandle_t h = probe_lt_for(devs[i]);
        if (!h) continue;
        cublasLtMatmulHeuristicResult_t rs[32]{};
        int got = 0;
        if (cublasLtMatmulAlgoGetHeuristic(h, op, a, b, c, c, pref, 32, rs, &got) == CUBLAS_STATUS_SUCCESS) {
            for (int j = 0; j < got; ++j) {
                if (rs[j].state != CUBLAS_STATUS_SUCCESS) continue;
                if (fn(rs[j].algo, rs[j].workspaceSize)) break;
            }
        }
        (void) cudaGetLastError();
    }
    cublasLtMatmulPreferenceDestroy(pref);
}

// `probe` supplies the heuristic candidates and `check` is the set of devices every candidate must accept.
Shape& select_shape(Shape& s, const Devices& probe, const Devices& check, int M, int K) {
    s.tried = true;
    const core::OnDevice on(probe.first);
    if (!probe_lt_for(probe.first)) return s;

    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = cublasLtMatmulDescCreate(&s.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(s.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) ==
                  CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&s.a, CUDA_R_16F, (uint64_t) K, (uint64_t) M, K) == CUBLAS_STATUS_SUCCESS;

    cublasLtMatrixLayout_t b512 = nullptr, c512 = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&b512, CUDA_R_16F, (uint64_t) K, 512, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c512, CUDA_R_32F, (uint64_t) M, 512, M) == CUBLAS_STATUS_SUCCESS;

    bool found = false;
    if (ok)
        for_each_heuristic(probe, s.op, s.a, b512, c512, [&](const cublasLtMatmulAlgo_t& algo, size_t ws) {
            int id = -1;
            if (!algo_is_single_pass_zero_ws(algo, ws, &id)) return false;
            for (int pw : kProbeWidths)
                if (!check_algo_at_width(check, s.op, s.a, M, pw, K, algo)) return false;
            s.ref_algo = algo;
            s.ref_id = id;
            found = true;
            return true;
        });
    if (b512) cublasLtMatrixLayoutDestroy(b512);
    if (c512) cublasLtMatrixLayoutDestroy(c512);

    if (found) s.fast_widths.resize((size_t) kFastWidthMax + 1);
    s.ok = ok && found;
    (void) cudaGetLastError();
    return s;
}

size_t bucket_index(int N) {
    for (size_t i = 0; i < kNumBuckets; ++i)
        if (N <= kBucketHi[i]) return i;
    return kNumBuckets - 1;
}

const cublasLtMatmulAlgo_t& bucket_algo(Shape& s, size_t bi, const Devices& probe, const Devices& check, int M, int K) {
    BucketEntry& be = s.buckets[bi];
    if (be.tried) return be.ok ? be.algo : s.ref_algo;
    be.tried = true;

    const int hi = kBucketHi[bi];
    const core::OnDevice on(probe.first);
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    bool ok = cublasLtMatrixLayoutCreate(&b, CUDA_R_16F, (uint64_t) K, (uint64_t) hi, K) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) M, (uint64_t) hi, M) == CUBLAS_STATUS_SUCCESS;
    if (ok)
        for_each_heuristic(probe, s.op, s.a, b, c, [&](const cublasLtMatmulAlgo_t& algo, size_t ws) {
            int id = -1;
            if (!algo_is_single_pass_zero_ws(algo, ws, &id) || id != s.ref_id) return false;
            if (check_algo_at_width(check, s.op, s.a, M, hi, K, algo) &&
                check_algo_at_width(check, s.op, s.a, M, hi - 1, K, algo)) {
                be.algo = algo;
                be.ok = true;
                return true;
            }
            return false;
        });
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
    (void) cudaGetLastError();
    return be.ok ? be.algo : s.ref_algo;
}

WidthEntry& width_entry(Shape& s, int N, const Devices& probe, const Devices& check, int M, int K) {
    WidthEntry& we = (N >= 1 && N <= kFastWidthMax) ? s.fast_widths[(size_t) N] : s.wide_widths[N];
    if (we.ready) return we;
    we.ready = true;
    if (cublasLtMatrixLayoutCreate(&we.b, CUDA_R_16F, (uint64_t) K, (uint64_t) N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&we.c, CUDA_R_32F, (uint64_t) M, (uint64_t) N, M) != CUBLAS_STATUS_SUCCESS) {
        if (we.b) cublasLtMatrixLayoutDestroy(we.b);
        if (we.c) cublasLtMatrixLayoutDestroy(we.c);
        we.b = we.c = nullptr;
        return we;
    }
    const cublasLtMatmulAlgo_t& cand = bucket_algo(s, bucket_index(N), probe, check, M, K);
    if (check_algo_on_devs(check, s.op, s.a, we.b, we.c, cand)) {
        we.algo = cand;
        we.ok = true;
    } else if (check_algo_on_devs(check, s.op, s.a, we.b, we.c, s.ref_algo)) {
        we.algo = s.ref_algo;
        we.ok = true;
    }
    return we;
}

struct Selection {
    Shape* shape = nullptr;
    Devices probe;
    Devices check;
};

// Pin one algorithm across both cards whenever they share one, preserving identical reduction order for rows that
// move between cards. Otherwise each card uses its own heuristics; `dev` determines the fallback shape.
Selection select_for(int dev, int ref_device, int peer_device, int M, int K) {
    const int pdev = (peer_device >= 0 && peer_device != ref_device) ? peer_device : -1;
    if (pdev >= 0) {
        const Devices both{ref_device, pdev};
        Shape& shared = g_shared[{ref_device, pdev, M, K}];
        if (!shared.tried) select_shape(shared, both, both, M, K);
        if (shared.ok) return {&shared, both, both};
    }
    const Devices one{dev, -1};
    Shape& single = g_dev[{dev, M, K}];
    if (!single.tried) select_shape(single, one, one, M, K);
    return {&single, one, one};
}

}  // namespace

bool stq_lt_gemm_f16(cublasLtHandle_t lt, int dev, int ref_device, int peer_device, int M, int N, int K,
                     const uint16_t* W, const uint16_t* X, float* Y, cudaStream_t stream) {
    if (!lt || M <= 0 || N <= 0 || K <= 0) return false;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    cublasLtMatmulAlgo_t algo{};
    {
        std::lock_guard<std::mutex> lk(g_mu);
        const Selection sel = select_for(dev, ref_device, peer_device, M, K);
        if (!sel.shape || !sel.shape->ok) return false;
        const WidthEntry& we = width_entry(*sel.shape, N, sel.probe, sel.check, M, K);
        if (!we.ok) return false;
        op = sel.shape->op;
        a = sel.shape->a;
        b = we.b;
        c = we.c;
        algo = we.algo;
    }
    const float one = 1.0f, zero = 0.0f;
    return cublasLtMatmul(lt, op, &one, W, a, X, b, &zero, Y, c, Y, c, &algo, nullptr, 0, stream) ==
           CUBLAS_STATUS_SUCCESS;
}

}  // namespace basalt::models::hy4flash
