#!POPCORN leaderboard histogram_v3
"""GPU MODE histogram_v3 — Single-Launch Zero-Memset 256-bit LDG.256 Histogram (v7)
Upgrades over v6 (13.64us B200 vs Nebius #1 10.215us; 13.42us H100 #3; 18.06us A100 #1):
1. Eliminates separate cudaMemsetAsync(d_out, 0, 2048) launch (~2.5-3.5us saved on a 10us kernel!):
   - Persistent pre-zeroed L2-resident g_hist[256] + PTX atom.acq_rel.gpu.global.add.u32 done_cnt!
   - Last block copies out[tid] = ld.acquire(g_hist[tid]) and resets g_hist[tid] = 0 in the SAME launch!
2. Blackwell sm_100 native 256-bit ld.global.v8.b32 (32 bytes = 32 uint8s per load!), 2x unrolled = 64B/iter.
3. Adaptive grid sizing (num_sms for small <=3MB inputs to halve launch/atomic overhead; num_sms*2 for larger).
4. Keeps zero-conflict 32-way lane-private smem[256][32] + swizzled zero-conflict reduction!
"""

from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

struct HistStateV7 {
    unsigned long long* g_hist = nullptr;
    unsigned int* done_cnt = nullptr;
    int num_sms = 0;
    bool attr_set = false;

    void init() {
        if (!g_hist) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
            cudaMalloc(&g_hist, 256 * sizeof(unsigned long long));
            cudaMalloc(&done_cnt, sizeof(unsigned int));
            cudaMemset(g_hist, 0, 256 * sizeof(unsigned long long));
            cudaMemset(done_cnt, 0, sizeof(unsigned int));
        }
    }
};

static HistStateV7 g_hist7;

struct alignas(32) u32x8 {
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
};

__device__ __forceinline__ u32x8 ld256_u8(const void* ptr) {
    u32x8 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm(
        "ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.r0), "=r"(v.r1), "=r"(v.r2), "=r"(v.r3),
          "=r"(v.r4), "=r"(v.r5), "=r"(v.r6), "=r"(v.r7)
        : "l"(ptr)
    );
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    uint4 lo = p[0];
    uint4 hi = p[1];
    v.r0 = lo.x; v.r1 = lo.y; v.r2 = lo.z; v.r3 = lo.w;
    v.r4 = hi.x; v.r5 = hi.y; v.r6 = hi.z; v.r7 = hi.w;
#endif
    return v;
}

__device__ __forceinline__ unsigned int atom_acq_rel_add_u32(unsigned int* ptr, unsigned int val) {
    unsigned int old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(ptr), "r"(val) : "memory");
    return old;
}

__device__ __forceinline__ unsigned long long ld_acquire_u64(const unsigned long long* ptr) {
    unsigned long long val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
}

__device__ __forceinline__ void count_word_v7(uint32_t w, uint32_t smem[256][32], int lane) {
    atomicAdd(&smem[w & 0xFFu][lane], 1u);
    atomicAdd(&smem[(w >> 8) & 0xFFu][lane], 1u);
    atomicAdd(&smem[(w >> 16) & 0xFFu][lane], 1u);
    atomicAdd(&smem[w >> 24][lane], 1u);
}

__device__ __forceinline__ void count_u32x8_v7(u32x8 v, uint32_t smem[256][32], int lane) {
    count_word_v7(v.r0, smem, lane);
    count_word_v7(v.r1, smem, lane);
    count_word_v7(v.r2, smem, lane);
    count_word_v7(v.r3, smem, lane);
    count_word_v7(v.r4, smem, lane);
    count_word_v7(v.r5, smem, lane);
    count_word_v7(v.r6, smem, lane);
    count_word_v7(v.r7, smem, lane);
}

__global__ void __launch_bounds__(256, 3) hist_u8_v7_kernel(
    const uint8_t* __restrict__ data_raw,
    size_t n,
    unsigned long long* __restrict__ g_hist,
    unsigned int* __restrict__ done_cnt,
    unsigned long long* __restrict__ out
) {
    __shared__ uint32_t smem[256][32];
    __shared__ int is_last;

    int tid = threadIdx.x;
    int lane = tid & 31;

    uint4* sm4 = reinterpret_cast<uint4*>(&smem[0][0]);
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm4[i * 256 + tid] = z4;
    }
    __syncthreads();

    size_t n_vec32 = n >> 5;
    size_t stride = (size_t)gridDim.x * 256;
    size_t idx = (size_t)blockIdx.x * 256 + tid;

    size_t stride2 = stride * 2;
    for (; idx + stride < n_vec32; idx += stride2) {
        u32x8 v0 = ld256_u8(data_raw + (idx << 5));
        u32x8 v1 = ld256_u8(data_raw + ((idx + stride) << 5));
        count_u32x8_v7(v0, smem, lane);
        count_u32x8_v7(v1, smem, lane);
    }
    for (; idx < n_vec32; idx += stride) {
        count_u32x8_v7(ld256_u8(data_raw + (idx << 5)), smem, lane);
    }
    if (blockIdx.x == 0) {
        size_t tail_base = n_vec32 << 5;
        if (tail_base + (size_t)tid < n) {
            atomicAdd(&smem[data_raw[tail_base + tid]][lane], 1u);
        }
    }
    __syncthreads();

    uint32_t sum = 0u;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        sum += smem[tid][(k + lane) & 31];
    }
    if (sum) {
        atomicAdd(&g_hist[tid], (unsigned long long)sum);
    }
    __syncthreads();

    if (tid == 0) {
        unsigned int finished = atom_acq_rel_add_u32(done_cnt, 1u) + 1u;
        is_last = (finished == gridDim.x) ? 1 : 0;
    }
    __syncthreads();

    if (is_last) {
        unsigned long long total = ld_acquire_u64(&g_hist[tid]);
        out[tid] = total;
        g_hist[tid] = 0ULL;
        if (tid == 0) *done_cnt = 0u;
    }
}

void fast_histogram_u8_v7(torch::Tensor data, torch::Tensor output) {
    g_hist7.init();
    if (!g_hist7.attr_set) {
        cudaFuncSetAttribute(
            hist_u8_v7_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        g_hist7.attr_set = true;
    }

    size_t n = (size_t)data.numel();
    size_t n_vec32 = n >> 5;
    unsigned long long* d_out = reinterpret_cast<unsigned long long*>(output.data_ptr<int64_t>());

    int blocks = (n <= 3000000) ? g_hist7.num_sms : (g_hist7.num_sms * 2);
    size_t max_blocks = (n_vec32 + 255) / 256;
    if (max_blocks < 1) max_blocks = 1;
    if ((size_t)blocks > max_blocks) blocks = (int)max_blocks;

    hist_u8_v7_kernel<<<blocks, 256>>>(
        data.data_ptr<uint8_t>(), n, g_hist7.g_hist, g_hist7.done_cnt, d_out
    );
}
"""

_MOD = load_inline(
    name="gpumode_histogram_v3_v7",
    cpp_sources="void fast_histogram_u8_v7(torch::Tensor data, torch::Tensor output);",
    cuda_sources=CUDA_SRC,
    functions=["fast_histogram_u8_v7"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    inp, out = data
    _MOD.fast_histogram_u8_v7(inp, out)
    return out
