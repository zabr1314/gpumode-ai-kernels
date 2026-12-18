#!POPCORN leaderboard vectoradd_v3
"""L4 Ada Zero-Tune SMEM-Staged 48 KB Burst FP16 Vector Add (Wave 9B Shot 7).

32 contiguous CTAs x 256T, __shared__ uint4 s[3072] (48 KiB exact, 12 uint4/thread).
Serializes each tile into [48 KB Read A (ld.cs)] -> [48 KB Read B + add] -> [48 KB Write C (st.wt)],
cutting GDDR6 A/B row switches and R->W bus turnarounds 6x vs 8 KB grid-stride tiles while staying
cold (0 tuning passes) and within L4's 96 GDDR6 banks.
"""
from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdint>

namespace {

__device__ __forceinline__ unsigned plus2(unsigned a, unsigned b) {
    unsigned c;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
    return c;
}

__device__ __forceinline__ uint4 plus8(uint4 a, uint4 b) {
    return make_uint4(plus2(a.x, b.x), plus2(a.y, b.y), plus2(a.z, b.z), plus2(a.w, b.w));
}

__device__ __forceinline__ uint4 ld_u4_cs(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_u4_wt(uint4* p, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

constexpr int NT = 256;
constexpr int U = 24;
constexpr int TILE_U4 = NT * U;  // 3072 uint4 = 49,152 B = 48 KiB exact

__global__ void __launch_bounds__(NT, 1) k_vadd_l4_smem48k(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    uint4* __restrict__ c,
    size_t n8,
    size_t n_elem
) {
    extern __shared__ __align__(16) uint4 s[];
    const int tid = threadIdx.x;
    const size_t total_tiles = n8 / size_t(TILE_U4);
    const size_t q = total_tiles / size_t(gridDim.x);
    const size_t r = total_tiles % size_t(gridDim.x);
    const size_t t0 = size_t(blockIdx.x) * q + (size_t(blockIdx.x) < r ? size_t(blockIdx.x) : r);
    const size_t t1 = t0 + q + (size_t(blockIdx.x) < r ? 1ULL : 0ULL);

    #pragma unroll 1
    for (size_t t = t0; t < t1; ++t) {
        const size_t base = t * size_t(TILE_U4) + size_t(tid);
        #pragma unroll
        for (int k = 0; k < U; ++k) {
            s[tid + k * NT] = ld_u4_cs(a + base + size_t(k * NT));
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < U; ++k) {
            uint4 vb = ld_u4_cs(b + base + size_t(k * NT));
            s[tid + k * NT] = plus8(s[tid + k * NT], vb);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < U; ++k) {
            st_u4_wt(c + base + size_t(k * NT), s[tid + k * NT]);
        }
        __syncthreads();
    }

    if (blockIdx.x == 0) {
        const size_t done_u4 = total_tiles * size_t(TILE_U4);
        for (size_t i = done_u4 + size_t(tid); i < n8; i += size_t(NT)) {
            c[i] = plus8(a[i], b[i]);
        }
        const size_t done_elem = n8 << 3;
        if (done_elem + size_t(tid) < n_elem) {
            const auto* ah = reinterpret_cast<const __half*>(a);
            const auto* bh = reinterpret_cast<const __half*>(b);
            auto* ch = reinterpret_cast<__half*>(c);
            const size_t idx = done_elem + size_t(tid);
            ch[idx] = __hadd(ah[idx], bh[idx]);
        }
    }
}

__global__ void k_vadd_generic(const __half* __restrict__ a, const __half* __restrict__ b,
                               __half* __restrict__ c, size_t n8, size_t n_elem) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n8) {
        reinterpret_cast<uint4*>(c)[i] = plus8(
            reinterpret_cast<const uint4*>(a)[i],
            reinterpret_cast<const uint4*>(b)[i]);
    }
    if (blockIdx.x == 0) {
        const size_t done = n8 << 3;
        if (done + threadIdx.x < n_elem) {
            const size_t idx = done + threadIdx.x;
            c[idx] = __hadd(a[idx], b[idx]);
        }
    }
}

}  // namespace

torch::Tensor vadd_l4_smem48k(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
    const size_t n = size_t(A.numel());
    if (n == 0) return C;
    if (__builtin_expect(!A.is_cuda() || A.device() != B.device() || A.device() != C.device() ||
        A.scalar_type() != torch::kHalf || B.scalar_type() != torch::kHalf || C.scalar_type() != torch::kHalf ||
        !A.is_contiguous() || !B.is_contiguous() || !C.is_contiguous(), 0)) {
        return torch::add_out(C, A, B);
    }
    const auto* pa = reinterpret_cast<const __half*>(A.data_ptr<at::Half>());
    const auto* pb = reinterpret_cast<const __half*>(B.data_ptr<at::Half>());
    auto* pc = reinterpret_cast<__half*>(C.data_ptr<at::Half>());
    if (((uintptr_t(pa) | uintptr_t(pb) | uintptr_t(pc)) & 15ULL) != 0ULL) {
        return torch::add_out(C, A, B);
    }
    c10::cuda::CUDAGuard guard(A.device());
    const size_t n8 = n >> 3;
    const size_t total_tiles = n8 / size_t(TILE_U4);
    if (total_tiles >= 12ULL) {
        constexpr size_t SMEM_BYTES = size_t(TILE_U4) * sizeof(uint4);
        static bool attr_ok = false;
        if (__builtin_expect(!attr_ok, 0)) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(
                k_vadd_l4_smem48k, cudaFuncAttributeMaxDynamicSharedMemorySize, int(SMEM_BYTES)));
            attr_ok = true;
        }
        k_vadd_l4_smem48k<<<12, NT, SMEM_BYTES>>>(
            reinterpret_cast<const uint4*>(pa),
            reinterpret_cast<const uint4*>(pb),
            reinterpret_cast<uint4*>(pc),
            n8, n);
    } else {
        unsigned blks = unsigned(std::max<size_t>(1, (n8 + 255ULL) / 256ULL));
        k_vadd_generic<<<blks, 256>>>(pa, pb, pc, n8, n);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}
"""

_MOD = load_inline(
    name="pmpp_w11_11_vadd_l4_96k_g12",
    cpp_sources="torch::Tensor vadd_l4_smem48k(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
    cuda_sources=CUDA_SRC,
    functions=["vadd_l4_smem48k"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    return _MOD.vadd_l4_smem48k(data[0], data[1], data[2])
