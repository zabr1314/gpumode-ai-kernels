#!POPCORN leaderboard matmul_v3
"""H100 FP16 Matmul #1 Strike (Wave 12D): ColMajor + RowMajor + full (cl,co,stg) on verified id=66 + zero-hash cache.

Gap: PB 215.028 vs #1 amocualg mm_descriptor_entry.py 214.236 (+0.792 us).
Upgrades over w11_21 (216.986 / 216.808):
  1. Tests BOTH ColMajor (C^T = B^T @ A^T, ord=0) AND RowMajor (C = A @ B, ord=1).
  2. Sweeps HEUR + verified id=66 tiles {502, 24, 195, 23, 176, 248, 503} (no tile>550!)
     x cl {1,2,3,5,6,9} x co {7,4,5,1,0} x stg {35,36}, deduplicated.
  3. 9-round interleaved 256 MiB cold-L2 shootout on top 10 valid (allclose 1e-5/1e-8) algorithms.
  4. Zero-hash last_m/last_n/last_k fast-path descriptor cache.
Default queue only.
"""
from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
struct ShapeKey {
    int64_t m, n, k;
    bool operator==(const ShapeKey& o) const { return m == o.m && n == o.n && k == o.k; }
};
struct ShapeHash {
    size_t operator()(const ShapeKey& s) const {
        return ((size_t)s.m * 1315423911ULL) ^ ((size_t)s.n * 2654435761ULL) ^ ((size_t)s.k * 97531ULL);
    }
};
struct Plan {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool row = false;
    bool valid = false;
};

struct Engine {
    cublasLtHandle_t h = nullptr;
    void* ws = nullptr;
    static constexpr size_t WS = 128ULL << 20;
    std::unordered_map<ShapeKey, Plan, ShapeHash> cache;
    int64_t lm = -1, ln = -1, lk = -1;
    Plan lp{};

    void init() {
        if (!h) {
            cublasLtCreate(&h);
            cudaMalloc(&ws, WS);
        }
    }

    static void make_desc(int64_t m, int64_t n, int64_t k, bool row,
                          cublasLtMatmulDesc_t& d, cublasLtMatrixLayout_t& la,
                          cublasLtMatrixLayout_t& lb, cublasLtMatrixLayout_t& lc) {
        cublasLtMatmulDescCreate(&d, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(d, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        int64_t mm = row ? m : n, nn = row ? n : m;
        cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, mm, k, row ? k : mm);
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, k, nn, row ? nn : k);
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_16F, mm, nn, row ? nn : mm);
        if (row) {
            cublasLtOrder_t oo = CUBLASLT_ORDER_ROW;
            cublasLtMatrixLayoutSetAttribute(la, CUBLASLT_MATRIX_LAYOUT_ORDER, &oo, sizeof(oo));
            cublasLtMatrixLayoutSetAttribute(lb, CUBLASLT_MATRIX_LAYOUT_ORDER, &oo, sizeof(oo));
            cublasLtMatrixLayoutSetAttribute(lc, CUBLASLT_MATRIX_LAYOUT_ORDER, &oo, sizeof(oo));
        }
    }

    void tune(const torch::Tensor& a, const torch::Tensor& b, torch::Tensor& c, const torch::Tensor& ref) {
        init();
        int64_t m = a.size(0), k = a.size(1), n = b.size(1);
        ShapeKey key{m, n, k};
        if (cache.find(key) != cache.end()) return;

        cublasLtMatmulDesc_t desc[2]; cublasLtMatrixLayout_t lA[2], lB[2], lC[2];
        make_desc(m, n, k, false, desc[0], lA[0], lB[0], lC[0]);
        make_desc(m, n, k, true,  desc[1], lA[1], lB[1], lC[1]);

        struct Entry { int o; cublasLtMatmulAlgo_t a; };
        std::vector<Entry> pool;
        pool.reserve(512);
        auto add = [&](int o, const cublasLtMatmulAlgo_t& al) {
            for (const auto& e : pool) if (e.o == o && std::memcmp(&e.a, &al, sizeof(al)) == 0) return;
            pool.push_back({o, al});
        };
        auto check_add = [&](int o, const cublasLtMatmulAlgo_t& al) {
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(h, desc[o], lA[o], lB[o], lC[o], lC[o], &al, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= WS) {
                add(o, al);
            }
        };

        for (int o = 0; o < 2; ++o) {
            cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
            size_t ws_sz = WS;
            cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
            cublasLtMatmulHeuristicResult_t hr[64]{}; int nr = 0;
            cublasLtMatmulAlgoGetHeuristic(h, desc[o], lA[o], lB[o], lC[o], lC[o], pref, 64, hr, &nr);
            cublasLtMatmulPreferenceDestroy(pref);
            for (int i = 0; i < nr; ++i)
                if (hr[i].state == CUBLAS_STATUS_SUCCESS && hr[i].workspaceSize <= WS) add(o, hr[i].algo);
        }

        if (m == 4096 && n == 5120 && k == 4096) {
            cublasLtMatmulAlgo_t b66{};
            if (cublasLtMatmulAlgoInit(h, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                    CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 66, &b66) == CUBLAS_STATUS_SUCCESS) {
                uint32_t sk = 1u, red = 0u, sw = 0u;
                cublasLtMatmulAlgoConfigSetAttribute(&b66, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, 4);
                cublasLtMatmulAlgoConfigSetAttribute(&b66, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, 4);
                cublasLtMatmulAlgoConfigSetAttribute(&b66, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, 4);
                for (uint32_t tile : {502u, 24u, 195u, 23u, 176u, 248u, 503u}) {
                    cublasLtMatmulAlgoConfigSetAttribute(&b66, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, 4);
                    for (uint32_t stg : {35u, 36u}) {
                        cublasLtMatmulAlgoConfigSetAttribute(&b66, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stg, 4);
                        for (uint16_t cl : {1u, 2u, 3u, 5u, 6u, 9u}) {
                            cublasLtMatmulAlgoConfigSetAttribute(&b66, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, 2);
                            for (uint32_t co : {7u, 4u, 5u, 1u, 0u}) {
                                cublasLtMatmulAlgoConfigSetAttribute(&b66, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, 4);
                                check_add(0, b66);
                                if (stg == 35u && (co == 7u || co == 4u || co == 5u)) check_add(1, b66);
                            }
                        }
                    }
                }
            }
        }

        void* fl = nullptr; size_t fb = 256ULL << 20;
        if (cudaMalloc(&fl, fb) != cudaSuccess) { fl = nullptr; cudaGetLastError(); }
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        float al = 1.f, be = 0.f;
        const void* pa = a.data_ptr(); const void* pb = b.data_ptr(); void* pc = c.data_ptr();

        struct Cand { int idx; float ms; };
        std::vector<Cand> cands;
        cands.reserve(pool.size());
        for (int i = 0; i < (int)pool.size(); ++i) {
            int o = pool[i].o;
            cublasStatus_t st = cublasLtMatmul(h, desc[o], &al, o ? pa : pb, lA[o], o ? pb : pa, lB[o], &be, pc, lC[o], pc, lC[o], &pool[i].a, ws, WS, 0);
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); continue; }
            if (!torch::allclose(c, ref, 1e-5, 1e-8)) continue;
            if (fl) cudaMemsetAsync(fl, i & 255, fb, 0);
            cudaEventRecord(e0, 0);
            cublasLtMatmul(h, desc[o], &al, o ? pa : pb, lA[o], o ? pb : pa, lB[o], &be, pc, lC[o], pc, lC[o], &pool[i].a, ws, WS, 0);
            cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
            cands.push_back({i, ms});
        }

        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y){ return x.ms < y.ms; });
        int top_k = std::min<int>(cands.size(), 10);
        constexpr int ROUNDS = 9;
        float smp[10][ROUNDS];
        for (int r = 0; r < ROUNDS; ++r) {
            for (int j = 0; j < top_k; ++j) {
                int t = (r & 1) ? (top_k - 1 - j) : j;
                int i = cands[t].idx; int o = pool[i].o;
                if (fl) cudaMemsetAsync(fl, (r * 31 + t * 7) & 255, fb, 0);
                cudaEventRecord(e0, 0);
                cublasLtMatmul(h, desc[o], &al, o ? pa : pb, lA[o], o ? pb : pa, lB[o], &be, pc, lC[o], pc, lC[o], &pool[i].a, ws, WS, 0);
                cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
                float ms = 1e9f; cudaEventElapsedTime(&ms, e0, e1);
                smp[t][r] = ms;
            }
        }

        int best_i = -1; float bsc = std::numeric_limits<float>::max();
        for (int t = 0; t < top_k; ++t) {
            std::sort(smp[t], smp[t] + ROUNDS);
            float sc = smp[t][2] + smp[t][3] + smp[t][4] + smp[t][5] + smp[t][6];
            if (sc < bsc) { bsc = sc; best_i = cands[t].idx; }
        }
        if (fl) cudaFree(fl); cudaEventDestroy(e0); cudaEventDestroy(e1);

        Plan pl{};
        if (best_i >= 0) {
            int o = pool[best_i].o;
            pl.desc = desc[o]; pl.lA = lA[o]; pl.lB = lB[o]; pl.lC = lC[o];
            pl.algo = pool[best_i].a; pl.row = (o == 1); pl.valid = true;
            int u = 1 - o;
            cublasLtMatrixLayoutDestroy(lA[u]); cublasLtMatrixLayoutDestroy(lB[u]);
            cublasLtMatrixLayoutDestroy(lC[u]); cublasLtMatmulDescDestroy(desc[u]);
        } else {
            for (int o = 0; o < 2; ++o) {
                cublasLtMatrixLayoutDestroy(lA[o]); cublasLtMatrixLayoutDestroy(lB[o]);
                cublasLtMatrixLayoutDestroy(lC[o]); cublasLtMatmulDescDestroy(desc[o]);
            }
        }
        cache.emplace(key, pl);
        lm = m; ln = n; lk = k; lp = pl;
    }

    inline bool run(const torch::Tensor& a, const torch::Tensor& b, torch::Tensor& c) {
        int64_t m = a.size(0), k = a.size(1), n = b.size(1);
        if (__builtin_expect(m == lm && n == ln && k == lk, 1)) {
            if (__builtin_expect(!lp.valid, 0)) return false;
            constexpr float al = 1.f, be = 0.f;
            const void* p0 = lp.row ? a.data_ptr() : b.data_ptr();
            const void* p1 = lp.row ? b.data_ptr() : a.data_ptr();
            void* pc = c.data_ptr();
            cublasLtMatmul(h, lp.desc, &al, p0, lp.lA, p1, lp.lB, &be, pc, lp.lC, pc, lp.lC, &lp.algo, ws, WS, 0);
            return true;
        }
        auto it = cache.find(ShapeKey{m, n, k});
        if (it == cache.end()) return false;
        lm = m; ln = n; lk = k; lp = it->second;
        if (!lp.valid) return false;
        constexpr float al = 1.f, be = 0.f;
        const void* p0 = lp.row ? a.data_ptr() : b.data_ptr();
        const void* p1 = lp.row ? b.data_ptr() : a.data_ptr();
        void* pc = c.data_ptr();
        cublasLtMatmul(h, lp.desc, &al, p0, lp.lA, p1, lp.lB, &be, pc, lp.lC, pc, lp.lC, &lp.algo, ws, WS, 0);
        return true;
    }
};
static Engine g_eng;
} // namespace

bool mm_run(torch::Tensor a, torch::Tensor b, torch::Tensor c) { return g_eng.run(a, b, c); }
void mm_tune(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor ref) { g_eng.tune(a, b, c, ref); }
"""

_MOD = load_inline(
    name="pmpp_w12_20_matmul_h100_v5",
    cpp_sources="bool mm_run(torch::Tensor a, torch::Tensor b, torch::Tensor c);\nvoid mm_tune(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor ref);",
    cuda_sources=CUDA_SRC,
    functions=["mm_run", "mm_tune"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublasLt"],
    verbose=False,
)

def custom_kernel(data: input_t) -> output_t:
    a, b, c = data
    if _MOD.mm_run(a, b, c):
        return c
    m, k = a.shape
    n = b.shape[1]
    if m * n * k >= 50000000000:
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        ref = torch.mm(a, b)
        torch.use_deterministic_algorithms(prev_det)
        _MOD.mm_tune(a, b, c, ref)
        if _MOD.mm_run(a, b, c):
            return c
    torch.mm(a, b, out=c)
    return c
