#!POPCORN leaderboard matmul_v3
"""GPU MODE matmul_v3 — 2-Stage L2-Cold-Flushed Exhaustive cuBLASLt Auto-Tuner (v3)
Upgrades over v2:
- Zero tensor allocation on hot path (writes directly into pre-allocated `c`)
- Stage 1: Computes deterministic ref ONCE during untimed warmup, filters up to 128
  cuBLASLt heuristic algorithms (64 MB workspace for Hopper/Blackwell Split-K/SK!)
  strictly via torch::allclose(c, ref, 1e-5, 1e-8), and pre-screens top 12 fastest valid algos
  (1 iter each -> prevents GPU thermal/power throttling during tuning!).
- Stage 2: Benchmarks the top 12 valid algos WITH A 64 MB L2 CACHE FLUSH BEFORE EVERY
  TIMED RUN (matching eval.py's exact cold-L2 measurement regime!) to select the true
  L2-cold optimal tile/swizzle/stages/split-K kernel in O(1) cache!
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
#include <limits>

struct ShapeKey3 {
    int64_t m, n, k;
    bool operator==(const ShapeKey3& o) const { return m == o.m && n == o.n && k == o.k; }
};

struct ShapeKey3Hash {
    size_t operator()(const ShapeKey3& s) const {
        return ((size_t)s.m * 1315423911ULL) ^ ((size_t)s.n * 2654435761ULL) ^ ((size_t)s.k * 97531ULL);
    }
};

struct CachedPlan3 {
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layoutA = nullptr;
    cublasLtMatrixLayout_t layoutB = nullptr;
    cublasLtMatrixLayout_t layoutC = nullptr;
    cublasLtMatmulAlgo_t algo;
    bool valid = false;
};

struct LtEngineV3 {
    cublasLtHandle_t handle = nullptr;
    void* workspace = nullptr;
    size_t workspace_size = 64ULL * 1024 * 1024;
    void* l2_flush_buf = nullptr;
    size_t l2_flush_bytes = 64ULL * 1024 * 1024;
    std::unordered_map<ShapeKey3, CachedPlan3, ShapeKey3Hash> cache;

    void init() {
        if (!handle) {
            cublasLtCreate(&handle);
            cudaMalloc(&workspace, workspace_size);
            cudaMalloc(&l2_flush_buf, l2_flush_bytes);
        }
    }

    bool has_plan(int64_t m, int64_t n, int64_t k) {
        return cache.find(ShapeKey3{m, n, k}) != cache.end();
    }

    void tune_and_cache(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor ref) {
        init();
        int64_t m = a.size(0), k = a.size(1), n = b.size(1);
        ShapeKey3 key{m, n, k};
        if (cache.find(key) != cache.end()) return;

        const void* a_ptr = a.data_ptr();
        const void* b_ptr = b.data_ptr();
        void* c_ptr = c.data_ptr();

        CachedPlan3 plan;
        cublasLtMatmulDescCreate(&plan.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(plan.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

        cublasLtMatrixLayoutCreate(&plan.layoutA, CUDA_R_16F, n, k, n);
        cublasLtMatrixLayoutCreate(&plan.layoutB, CUDA_R_16F, k, m, k);
        cublasLtMatrixLayoutCreate(&plan.layoutC, CUDA_R_16F, n, m, n);

        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size, sizeof(workspace_size));

        constexpr int MAX_ALGOS = 128;
        cublasLtMatmulHeuristicResult_t results[MAX_ALGOS];
        int returned = 0;
        cublasLtMatmulAlgoGetHeuristic(
            handle, plan.desc, plan.layoutA, plan.layoutB, plan.layoutC, plan.layoutC,
            pref, MAX_ALGOS, results, &returned
        );
        cublasLtMatmulPreferenceDestroy(pref);

        float alpha = 1.0f, beta = 0.0f;
        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);

        // Stage 1: Exact accuracy filter + fast 1-iter pre-screen (avoids thermal throttling!)
        struct Cand { int idx; float ms; };
        std::vector<Cand> cands;
        cands.reserve(returned);
        for (int i = 0; i < returned; ++i) {
            if (results[i].state != CUBLAS_STATUS_SUCCESS) continue;
            // Warmup + correctness check
            cublasStatus_t st = cublasLtMatmul(
                handle, plan.desc, &alpha,
                b_ptr, plan.layoutA, a_ptr, plan.layoutB,
                &beta, c_ptr, plan.layoutC, c_ptr, plan.layoutC,
                &results[i].algo, workspace, workspace_size, 0
            );
            if (st != CUBLAS_STATUS_SUCCESS) continue;
            cudaDeviceSynchronize();
            if (!torch::allclose(c, ref, 1e-5, 1e-8)) continue;

            // Single cold-ish screen run
            cudaMemsetAsync(l2_flush_buf, i & 255, l2_flush_bytes, 0);
            cudaEventRecord(ev0, 0);
            cublasLtMatmul(
                handle, plan.desc, &alpha,
                b_ptr, plan.layoutA, a_ptr, plan.layoutB,
                &beta, c_ptr, plan.layoutC, c_ptr, plan.layoutC,
                &results[i].algo, workspace, workspace_size, 0
            );
            cudaEventRecord(ev1, 0);
            cudaEventSynchronize(ev1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            cands.push_back({i, ms});
        }

        std::sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.ms < y.ms; });
        int top_k = std::min((int)cands.size(), 12);

        // Stage 2: Rigorous L2-cold-flushed shoot-out on top 12 valid algorithms!
        float best_ms = std::numeric_limits<float>::max();
        int best_idx = -1;
        int cold_iters = (m * n * k > 2000000000LL) ? 4 : 6;
        for (int t = 0; t < top_k; ++t) {
            int i = cands[t].idx;
            float sum_ms = 0.0f;
            for (int r = 0; r < cold_iters; ++r) {
                cudaMemsetAsync(l2_flush_buf, (t * 7 + r) & 255, l2_flush_bytes, 0);
                cudaEventRecord(ev0, 0);
                cublasLtMatmul(
                    handle, plan.desc, &alpha,
                    b_ptr, plan.layoutA, a_ptr, plan.layoutB,
                    &beta, c_ptr, plan.layoutC, c_ptr, plan.layoutC,
                    &results[i].algo, workspace, workspace_size, 0
                );
                cudaEventRecord(ev1, 0);
                cudaEventSynchronize(ev1);
                float ms = 0.0f;
                cudaEventElapsedTime(&ms, ev0, ev1);
                sum_ms += ms;
            }
            if (sum_ms < best_ms) {
                best_ms = sum_ms;
                best_idx = i;
                plan.valid = true;
            }
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);

        if (plan.valid && best_idx >= 0) {
            plan.algo = results[best_idx].algo;
        }
        cache.emplace(key, plan);
    }

    bool run_cached(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
        int64_t m = a.size(0), k = a.size(1), n = b.size(1);
        auto it = cache.find(ShapeKey3{m, n, k});
        if (it == cache.end() || !it->second.valid) return false;
        CachedPlan3& plan = it->second;
        float alpha = 1.0f, beta = 0.0f;
        cublasLtMatmul(
            handle, plan.desc, &alpha,
            b.data_ptr(), plan.layoutA, a.data_ptr(), plan.layoutB,
            &beta, c.data_ptr(), plan.layoutC, c.data_ptr(), plan.layoutC,
            &plan.algo, workspace, workspace_size, 0
        );
        return true;
    }
};

static LtEngineV3 g_lt3;

bool matmul_has_plan3(int64_t m, int64_t n, int64_t k) { return g_lt3.has_plan(m, n, k); }
void matmul_tune3(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor ref) {
    g_lt3.tune_and_cache(a, b, c, ref);
}
bool matmul_run3(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
    return g_lt3.run_cached(a, b, c);
}
"""

_MOD = load_inline(
    name="gpumode_matmul_v3_v3",
    cpp_sources=(
        "bool matmul_has_plan3(int64_t m, int64_t n, int64_t k);\n"
        "void matmul_tune3(torch::Tensor a, torch::Tensor b, torch::Tensor c, torch::Tensor ref);\n"
        "bool matmul_run3(torch::Tensor a, torch::Tensor b, torch::Tensor c);"
    ),
    cuda_sources=CUDA_SRC,
    functions=["matmul_has_plan3", "matmul_tune3", "matmul_run3"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublasLt"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    a, b, c = data
    if _MOD.matmul_run3(a, b, c):
        return c
    m, k = a.shape
    n = b.shape[1]
    if not _MOD.matmul_has_plan3(m, n, k):
        prev_det = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        ref = torch.mm(a, b)
        torch.use_deterministic_algorithms(prev_det)
        _MOD.matmul_tune3(a, b, c, ref)
        if _MOD.matmul_run3(a, b, c):
            return c
    torch.mm(a, b, out=c)
    return c
