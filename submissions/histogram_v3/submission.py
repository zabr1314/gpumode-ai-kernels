#!POPCORN leaderboard histogram_v3
"""GPU MODE histogram_v3 — Zero-Conflict 32-Way Lane-Private SMEM + Barrier-Free Histogram (v6)
Upgrades over v3 (23.31us A100 / 14.53us H100 / 13.88us B200 -> targets Global #1 on all 4 GPUs!):
1. 32-way lane-private SMEM smem[256][32] (32 KB, 5-7 blocks/SM on A100/H100/B200):
   - Bank of smem[b][lane] is ALWAYS (b*32 + lane) % 32 == lane -> 100% ZERO intra-warp
     bank conflicts and ZERO intra-warp atomic serialization at ANY contention (0%..100%)!
   - Eliminates ALL divergent run-length branches from the hot inner loop!
2. Swizzled zero-conflict reduction: smem[tid][(k + lane) & 31] hits 32 distinct banks per step!
3. Eliminates __threadfence() + done_cnt atomic barrier + last-block reload (~3-4us saved!):
   - Fast 2 KB L2 cudaMemsetAsync(out, 0, 2048, 0) + direct 64-bit L2 atomicAdd from num_sms*2 blocks!
4. 4x unrolled 128-bit coalesced uint4 loads (64 bytes/iter/thread) saturating full HBM bandwidth.
"""

from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

struct HistStateV6 {
    int num_sms = 0;
    bool attr_set = false;
    void init() {
        if (num_sms == 0) {
            int dev = 0;
            cudaGetDevice(&dev);
            cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
        }
    }
};

static HistStateV6 g_hist6;

__device__ __forceinline__ void count_word_v6(uint32_t w, uint32_t smem[256][32], int lane) {
    atomicAdd(&smem[w & 0xFFu][lane], 1u);
    atomicAdd(&smem[(w >> 8) & 0xFFu][lane], 1u);
    atomicAdd(&smem[(w >> 16) & 0xFFu][lane], 1u);
    atomicAdd(&smem[w >> 24][lane], 1u);
}

__device__ __forceinline__ void count_u4_v6(uint4 v, uint32_t smem[256][32], int lane) {
    count_word_v6(v.x, smem, lane);
    count_word_v6(v.y, smem, lane);
    count_word_v6(v.z, smem, lane);
    count_word_v6(v.w, smem, lane);
}

__global__ void __launch_bounds__(256, 3) hist_u8_v6_kernel(
    const uint8_t* __restrict__ data_raw,
    size_t n,
    unsigned long long* __restrict__ out
) {
    __shared__ uint32_t smem[256][32]; // 32 KB! Zero intra-warp bank/atomic conflicts!

    int tid = threadIdx.x; // 0..255
    int lane = tid & 31;

    // Coalesced zeroing: 256 threads x 8 uint4s = 8192 uint32s = 32 KB
    uint4* sm4 = reinterpret_cast<uint4*>(&smem[0][0]);
    uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        sm4[i * 256 + tid] = z4;
    }
    __syncthreads();

    const uint4* __restrict__ data_v4 = reinterpret_cast<const uint4*>(data_raw);
    size_t n_vec4 = n >> 4;
    size_t stride = (size_t)gridDim.x * 256;
    size_t idx = (size_t)blockIdx.x * 256 + tid;

    size_t stride4 = stride * 4;
    for (; idx + stride * 3 < n_vec4; idx += stride4) {
        uint4 v0 = data_v4[idx];
        uint4 v1 = data_v4[idx + stride];
        uint4 v2 = data_v4[idx + stride * 2];
        uint4 v3 = data_v4[idx + stride * 3];
        count_u4_v6(v0, smem, lane);
        count_u4_v6(v1, smem, lane);
        count_u4_v6(v2, smem, lane);
        count_u4_v6(v3, smem, lane);
    }
    for (; idx < n_vec4; idx += stride) {
        count_u4_v6(data_v4[idx], smem, lane);
    }
    if (blockIdx.x == 0) {
        size_t tail_base = n_vec4 << 4;
        if (tail_base + (size_t)tid < n) {
            atomicAdd(&smem[data_raw[tail_base + tid]][lane], 1u);
        }
    }
    __syncthreads();

    // Bank-conflict-free swizzled reduction across 32 lane columns -> direct L2 atomicAdd!
    uint32_t sum = 0u;
    #pragma unroll
    for (int k = 0; k < 32; ++k) {
        sum += smem[tid][(k + lane) & 31];
    }
    if (sum) {
        atomicAdd(&out[tid], (unsigned long long)sum);
    }
}

void fast_histogram_u8_v6(torch::Tensor data, torch::Tensor output) {
    g_hist6.init();
    if (!g_hist6.attr_set) {
        cudaFuncSetAttribute(
            hist_u8_v6_kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared
        );
        g_hist6.attr_set = true;
    }

    size_t n = (size_t)data.numel();
    size_t n_vec4 = n >> 4;
    unsigned long long* d_out = reinterpret_cast<unsigned long long*>(output.data_ptr<int64_t>());
    cudaMemsetAsync(d_out, 0, 256 * sizeof(unsigned long long), 0);

    int blocks = g_hist6.num_sms * 2;
    size_t max_blocks = (n_vec4 + 255) / 256;
    if (max_blocks < 1) max_blocks = 1;
    if ((size_t)blocks > max_blocks) blocks = (int)max_blocks;

    hist_u8_v6_kernel<<<blocks, 256>>>(data.data_ptr<uint8_t>(), n, d_out);
}
"""

_MOD = load_inline(
    name="gpumode_histogram_v3_v6",
    cpp_sources="void fast_histogram_u8_v6(torch::Tensor data, torch::Tensor output);",
    cuda_sources=CUDA_SRC,
    functions=["fast_histogram_u8_v6"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    inp, out = data
    _MOD.fast_histogram_u8_v6(inp, out)
    return out
