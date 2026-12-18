#!POPCORN leaderboard matmul_v3
"""L4 Zero-Heat Hardcoded #1 Strike (Wave 11A, from w10_23_l4_v2 #986609).

- w10_23_l4_v2 proved L4's 72 W TDP drops SM clock 2025 -> 1005 MHz after autotuning,
  and uncovered ord=0 (ColMajor C^T = B^T @ A^T) id=21, tile=24, stg=9, sw=0, co=0, sk=1, red=0
  running 2075.6 us (bit-exact eq=1, -185.4 us vs heuristic r=0 2261.0 us, -121.9 us vs #1 2197.5 us)!
- 0 tuning GEMMs -> 0 ms pre-run heat -> stays at full 2025 MHz boost clock.
- All other shapes fall back cleanly to torch.mm (bit-exact).
- Strict contiguity/dtype/alignment check + CUDAGuard + zero-init Algo/chk structs.
"""
from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CPP_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>

namespace {
struct ColdL4 {
    cublasLtHandle_t handle = nullptr;
    void* ws = nullptr;
    static constexpr size_t WS = 64ULL << 20;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    bool inited = false;
    bool ready = false;
    int cached_dev = -1;

    void init(int dev) {
        if (inited && cached_dev == dev) return;
        inited = true;
        cached_dev = dev;
        ready = false;
        int maj = 0, minr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return;
        if (cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return;
        if (maj != 8 || minr != 9) return;
        if (!handle && cublasLtCreate(&handle) != CUBLAS_STATUS_SUCCESS) { handle = nullptr; return; }
        if (!ws && cudaMalloc(&ws, WS) != cudaSuccess) { cudaGetLastError(); ws = nullptr; return; }
        constexpr int64_t m = 4096, n = 5120, k = 4096;
        if (!desc) {
            cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
            cublasOperation_t opN = CUBLAS_OP_N;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            cublasLtMatrixLayoutCreate(&lA, CUDA_R_16F, n, k, n);
            cublasLtMatrixLayoutCreate(&lB, CUDA_R_16F, k, m, k);
            cublasLtMatrixLayoutCreate(&lC, CUDA_R_16F, n, m, n);
        }
        cublasLtMatmulAlgo_t cand{};
        if (cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 21, &cand) == CUBLAS_STATUS_SUCCESS) {
            uint32_t tile = 20u, stages = 10u, co = 0u, sk = 1u, sw = 0u, red = 0u;
            cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
            cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages));
            cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
            cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, sizeof(co));
            cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
            cublasLtMatmulAlgoConfigSetAttribute(&cand, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
            cublasLtMatmulHeuristicResult_t chk{};
            if (cublasLtMatmulAlgoCheck(handle, desc, lA, lB, lC, lC, &cand, &chk) == CUBLAS_STATUS_SUCCESS &&
                chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= WS) {
                algo = cand;
                ready = true;
            }
        }
    }

    bool run(const torch::Tensor& a, const torch::Tensor& b, const torch::Tensor& c) {
        if (!a.is_cuda() || a.device() != b.device() || a.device() != c.device() ||
            a.scalar_type() != at::kHalf || b.scalar_type() != at::kHalf || c.scalar_type() != at::kHalf ||
            a.dim() != 2 || b.dim() != 2 || c.dim() != 2 ||
            a.size(0) != 4096 || a.size(1) != 4096 || b.size(0) != 4096 || b.size(1) != 5120 ||
            c.size(0) != 4096 || c.size(1) != 5120 ||
            !a.is_contiguous() || !b.is_contiguous() || !c.is_contiguous()) return false;
        if ((uintptr_t(a.data_ptr()) | uintptr_t(b.data_ptr()) | uintptr_t(c.data_ptr())) & 15ULL) return false;
        c10::cuda::CUDAGuard guard(a.device());
        init(a.get_device());
        if (!ready) return false;
        constexpr float alpha = 1.0f, beta = 0.0f;
        return cublasLtMatmul(handle, desc, &alpha, b.data_ptr(), lA, a.data_ptr(), lB,
                              &beta, c.data_ptr(), lC, c.data_ptr(), lC,
                              &algo, ws, WS, 0) == CUBLAS_STATUS_SUCCESS;
    }
};
static ColdL4 g_eng;
}  // namespace

bool matmul_l4_cold_run(torch::Tensor a, torch::Tensor b, torch::Tensor c) {
    return g_eng.run(a, b, c);
}
"""

_MOD = load_inline(
    name="pmpp_w12_12_matmul_l4_id21_t20_s10",
    cpp_sources=CPP_SRC,
    functions=["matmul_l4_cold_run"],
    with_cuda=True,
    extra_cflags=["-O3"],
    extra_ldflags=["-lcublasLt"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    a, b, c = data
    if _MOD.matmul_l4_cold_run(a, b, c):
        return c
    torch.mm(a, b, out=c)
    return c
