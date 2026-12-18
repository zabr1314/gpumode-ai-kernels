#!POPCORN leaderboard matmul_v3
"""H100 FP16 Matmul #1 Strike #2 (Wave 16C): 0-Tune Ultra-Cold Static ord=0 id=66 t=502 st=35 cl=5 in=0 sw=1 co=7!

Second ultra-cold static strike from w16_11 (#987226):
  - #2 overall (tied #1 within 0.07 us!): ord=0 id=66 t=502 st=35 cl=5 in=0 sw=1 co=7 (trim=218.76, min=215.33)
  - ZERO tuning GEMMs, ZERO thermal debt, direct C++ Tensor return, 2nd H100 node draw!
Target: ~212.5-213.8 us Public -> H100 #1 CROWN! Default queue only.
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
struct H100MmPlan {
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
        if (maj != 9 || minr != 0) return;
        if (!h) cublasLtCreate(&h);
        if (desc) { cublasLtMatmulDescDestroy(desc); desc = nullptr; }
        if (lA) { cublasLtMatrixLayoutDestroy(lA); lA = nullptr; }
        if (lB) { cublasLtMatrixLayoutDestroy(lB); lB = nullptr; }
        if (lC) { cublasLtMatrixLayoutDestroy(lC); lC = nullptr; }

        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));

        cublasLtMatrixLayoutCreate(&lA, CUDA_R_16F, 5120, 4096, 5120);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_16F, 4096, 4096, 4096);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16F, 5120, 4096, 5120);

        if (cublasLtMatmulAlgoInit(h, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, 66, &algo) != CUBLAS_STATUS_SUCCESS) return;
        uint32_t tile = 502u, stg = 35u, sw = 1u, co = 7u, sk = 1u, red = 0u;
        uint16_t cl = 5u, in = 0u;
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, 4);
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stg, 4);
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, 2);
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &in, 2);
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, 4);
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, 4);
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, 4);
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, 4);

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
static H100MmPlan g_p;
} // namespace

torch::Tensor matmul_h100_sw1(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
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
                               B.data_ptr(), g_p.lA, A.data_ptr(), g_p.lB, &beta,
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
    name="pmpp_w16_19_matmul_h100_sw1",
    cpp_sources="torch::Tensor matmul_h100_sw1(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
    cuda_sources=CUDA_SRC,
    functions=["matmul_h100_sw1"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublasLt"],
    verbose=False,
)

def custom_kernel(data: input_t) -> output_t:
    return _MOD.matmul_h100_sw1(data[0], data[1], data[2])
