#!POPCORN leaderboard matmul_v3
"""A100 Matmul #1 Reclaim Strike (Wave 13B): zero-heat hardcoded ord=1 id=21 t=24 st=9 sw=0 co=0.

Unlocked by w13_03 (#987051, A100 cu130 full GetIds+CapGetAttribute sweep):
  #1 ord=1 id=21 t=24 st=9 sw=0 co=0 sk=1 eq=1 eqf=1 med=602.37 min=601.09 max=605.18 us
  vs torch.mm 610.82 us, old PB 651.365 us (-49.0 us!), and live #1 iamfreax.com 611.621 us (-9.25 us!).
Zero autotuning GEMMs (eliminates v5's 3,144-GEMM 400W thermal tax), 0 B workspace needed,
direct C++ Tensor return for (4096, 5120, 4096) on sm_80, clean at::mm_out fallback for all other shapes.
Default queue only.
"""
from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <cstdint>

namespace {
struct A100MmPlan {
    int dev = -1;
    bool ready = false;
    cublasLtHandle_t h = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
    cublasLtMatmulAlgo_t algo{};
    void* ws = nullptr;
    size_t ws_sz = 0;

    void init(int d) {
        if (dev == d) return;
        dev = d; ready = false;
        int maj = 0, minr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d);
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, d);
        if (maj != 8 || minr != 0) return;
        if (!h) cublasLtCreate(&h);
        if (desc) { cublasLtMatmulDescDestroy(desc); desc = nullptr; }
        if (lA) { cublasLtMatrixLayoutDestroy(lA); lA = nullptr; }
        if (lB) { cublasLtMatrixLayoutDestroy(lB); lB = nullptr; }
        if (lC) { cublasLtMatrixLayoutDestroy(lC); lC = nullptr; }

        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

        // ord=1 (RowMajor): A(4096x4096) * B(4096x5120) -> C(4096x5120)
        cublasLtOrder_t oo = CUBLASLT_ORDER_ROW;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_16F, 4096, 4096, 4096);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_16F, 4096, 5120, 5120);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16F, 4096, 5120, 5120);
        cublasLtMatrixLayoutSetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_ORDER, &oo, sizeof(oo));
        cublasLtMatrixLayoutSetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_ORDER, &oo, sizeof(oo));
        cublasLtMatrixLayoutSetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_ORDER, &oo, sizeof(oo));

        if (cublasLtMatmulAlgoInit(h, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 21, &algo) != CUBLAS_STATUS_SUCCESS) return;
        uint32_t tile = 24u, stg = 9u, sw = 0u, co = 0u, sk = 1u, red = 0u;
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stg, sizeof(stg));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, sizeof(co));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));

        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(h, desc, lA, lB, lC, lC, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS) {
            if (chk.workspaceSize > ws_sz) {
                if (ws) cudaFree(ws);
                ws_sz = chk.workspaceSize;
                cudaMalloc(&ws, ws_sz);
            }
            ready = true;
        }
    }
};
static A100MmPlan g_p;
} // namespace

torch::Tensor matmul_a100_cold(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
    if (__builtin_expect(
        A.dim() == 2 && B.dim() == 2 && C.dim() == 2 &&
        A.size(0) == 4096 && A.size(1) == 4096 && B.size(0) == 4096 && B.size(1) == 5120 &&
        C.size(0) == 4096 && C.size(1) == 5120 &&
        A.scalar_type() == at::kHalf && B.scalar_type() == at::kHalf && C.scalar_type() == at::kHalf &&
        A.is_cuda() && B.is_cuda() && C.is_cuda() &&
        A.is_contiguous() && B.is_contiguous() && C.is_contiguous(), 1)) {
        const c10::cuda::CUDAGuard guard(A.device());
        g_p.init(A.get_device());
        if (__builtin_expect(g_p.ready, 1)) {
            const float alpha = 1.0f, beta = 0.0f;
            if (__builtin_expect(
                cublasLtMatmul(g_p.h, g_p.desc, &alpha,
                               A.data_ptr(), g_p.lA, B.data_ptr(), g_p.lB, &beta,
                               C.data_ptr(), g_p.lC, C.data_ptr(), g_p.lC,
                               &g_p.algo, g_p.ws, g_p.ws_sz, 0) == CUBLAS_STATUS_SUCCESS, 1)) {
                return C;
            }
        }
    }
    return at::mm_out(C, A, B);
}
"""

_MOD = load_inline(
    name="pmpp_w13_09_matmul_a100_cold",
    cpp_sources="torch::Tensor matmul_a100_cold(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
    cuda_sources=CUDA_SRC,
    functions=["matmul_a100_cold"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublasLt"],
    verbose=False,
)

def custom_kernel(data: input_t) -> output_t:
    return _MOD.matmul_a100_cold(data[0], data[1], data[2])
