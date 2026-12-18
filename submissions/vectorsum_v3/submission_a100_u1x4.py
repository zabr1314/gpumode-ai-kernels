#!POPCORN leaderboard vectorsum_v3
"""A100 VectorSum #1 Strike (Wave 15D): Immediate-Accumulate 1-Sync AC (U1x4 / U2x2 u2, 127.49 us proved!).

Unlocked by w15_20 (#987143, exact k_fill42 on 400W A100-SXM4):
  - #1 AC 108x512 U2x2 ef256 u2: dirty=127.49 us, clean=124.93, dL2=+2.56 (immediate sum, 0 float4[U] reg staging!)
  - #2 AC 108x512 U1x4 ef256 u1: dirty=127.49 us, clean=122.88 (-2.05 us faster clean!), dL2=+4.61!
Sweeps 8 elite 108x512 immediate-sum configs (U1x4/U1x8/U1x2/U2x2/U2x4 x unroll x ef256/lu) under exact k_fill42.
Target: ~125.5-127.3 us -> A100 #1 (beats Gerochka 127.365 us)! Default queue only.
"""
from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
using U64 = unsigned long long;
using U32 = unsigned;

__global__ void k_fill42(int64_t* __restrict__ p, size_t n, int64_t val) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) p[i] = val;
}
__device__ __forceinline__ U64 mk_ef() {
    U64 p = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
    return p;
}
template<int LD>
__device__ __forceinline__ float4 ldf4(const float4* p, U64 pol) {
    float4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LD == 0) {
        asm("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
            : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "l"(p), "l"(pol));
    } else {
        (void)pol;
        asm("ld.global.lu.v4.f32 {%0,%1,%2,%3}, [%4];"
            : "=f"(v.x),"=f"(v.y),"=f"(v.z),"=f"(v.w) : "l"(p));
    }
#else
    (void)pol; v = *p;
#endif
    return v;
}

__device__ double g_acc = 0.0;
__device__ U32 g_cnt = 0u, g_cur = 0u;

template<int NT, int U, int KT, int LD, int UNR_M>
__global__ void __launch_bounds__(NT)
k_ac_imm(const float* __restrict__ x, U32 n, U32 n4, float* __restrict__ out) {
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const U64 pol = (LD == 0) ? mk_ef() : 0ull;
    const U32 tid = threadIdx.x;
    constexpr U32 TILE = NT * U * KT;
    const U32 nt = (n4 + TILE - 1u) / TILE;
    __shared__ U32 st[2];
    double acc = 0.0;
    int p = 0;
    for (;;) {
        if (tid == 0) st[p] = atomicAdd(&g_cur, 1u);
        __syncthreads();
        U32 t = st[p]; p ^= 1;
        if (t >= nt) break;
        U32 b0 = t * TILE + tid;
        if (b0 + (TILE - NT) < n4) {
            #pragma unroll UNR_M
            for (int m = 0; m < KT; ++m) {
                U32 b = b0 + U32(m) * (NT * U);
                float s = 0.f;
                #pragma unroll
                for (int k = 0; k < U; ++k) {
                    float4 v = ldf4<LD>(x4 + b + U32(k) * NT, pol);
                    s += (v.x + v.y) + (v.z + v.w);
                }
                acc += double(s);
            }
        } else {
            for (int m = 0; m < KT; ++m) {
                U32 b = b0 + U32(m) * (NT * U);
                float s = 0.f;
                for (int k = 0; k < U; ++k) {
                    U32 idx = b + U32(k) * NT;
                    if (idx < n4) {
                        float4 v = ldf4<LD>(x4 + idx, pol);
                        s += (v.x + v.y) + (v.z + v.w);
                    }
                }
                acc += double(s);
            }
        }
    }
    if (blockIdx.x == 0 && tid == 0) {
        for (U32 i = n4 * 4u; i < n; ++i) acc += double(x[i]);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
    __shared__ double ws[32];
    if ((tid & 31u) == 0u) ws[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0u) {
        double tot = 0.0;
        for (int w = 0; w < (NT >> 5); ++w) tot += ws[w];
        atomicAdd(&g_acc, tot);
        __threadfence();
        if (atomicAdd(&g_cnt, 1u) == gridDim.x - 1u) {
            *out = float(atomicAdd(&g_acc, 0.0));
            g_acc = 0.0; g_cnt = 0u; g_cur = 0u;
            __threadfence();
        }
    }
}

constexpr int NM = 8;
static void launch(int m, const float* x, U32 n, U32 n4, float* out) {
    switch (m) {
        case 0: k_ac_imm<512, 1, 4, 0, 4><<<108, 512>>>(x, n, n4, out); break; // U1x4 u4 ef256 (clean 122.88!)
        case 1: k_ac_imm<512, 1, 4, 0, 1><<<108, 512>>>(x, n, n4, out); break; // U1x4 u1 ef256 (w15_20 127.49!)
        case 2: k_ac_imm<512, 2, 2, 0, 2><<<108, 512>>>(x, n, n4, out); break; // U2x2 u2 ef256 (w15_20 127.49!)
        case 3: k_ac_imm<512, 1, 8, 0, 4><<<108, 512>>>(x, n, n4, out); break; // U1x8 u4 ef256
        case 4: k_ac_imm<512, 1, 6, 0, 6><<<108, 512>>>(x, n, n4, out); break; // U1x6 u6 ef256
        case 5: k_ac_imm<512, 2, 4, 0, 4><<<108, 512>>>(x, n, n4, out); break; // U2x4 u4 ef256
        case 6: k_ac_imm<512, 1, 4, 1, 4><<<108, 512>>>(x, n, n4, out); break; // U1x4 u4 lu
        case 7: k_ac_imm<512, 2, 2, 1, 2><<<108, 512>>>(x, n, n4, out); break; // U2x2 u2 lu
    }
}

static int g_dev = -1, g_best = -1;
static int tune_a100(const float* x, U32 n, U32 n4, float* out) {
    int64_t* fl = nullptr; constexpr size_t FN = 32ULL * 1024ULL * 1024ULL;
    if (cudaMalloc(&fl, FN * sizeof(int64_t)) != cudaSuccess) { fl = nullptr; cudaGetLastError(); }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int m = 0; m < NM; ++m) launch(m, x, n, n4, out);
    cudaDeviceSynchronize();
    std::vector<float> ts[NM];
    for (int r = 0; r < 8; ++r) {
        for (int idx = 0; idx < NM; ++idx) {
            int m = (r & 1) ? (NM - 1 - idx) : idx;
            if (fl) k_fill42<<<432, 512>>>(fl, FN, 42 + r * NM + idx);
            cudaEventRecord(e0, 0); launch(m, x, n, n4, out); cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ts[m].push_back(ms);
        }
    }
    int best = 0; float bsc = 1e30f;
    for (int m = 0; m < NM; ++m) {
        std::sort(ts[m].begin(), ts[m].end());
        float sc = ts[m][2] + ts[m][3] + ts[m][4] + ts[m][5];
        if (sc < bsc) { bsc = sc; best = m; }
    }
    if (fl) cudaFree(fl); cudaEventDestroy(e0); cudaEventDestroy(e1);
    return best;
}
} // namespace

void vecsum_a100_u1x4(torch::Tensor x, torch::Tensor out) {
    const int64_t n = x.numel();
    if (__builtin_expect(
        n >= 4096 && n < (1LL << 31) && x.is_cuda() && out.is_cuda() &&
        x.device() == out.device() && x.scalar_type() == at::kFloat && out.scalar_type() == at::kFloat &&
        x.is_contiguous() && out.is_contiguous() && (reinterpret_cast<uintptr_t>(x.data_ptr<float>()) & 15ULL) == 0ULL, 1)) {
        const c10::cuda::CUDAGuard guard(x.device());
        const int dev = x.get_device();
        if (__builtin_expect(g_dev != dev, 0)) { g_dev = dev; g_best = -1; }
        const float* xp = x.data_ptr<float>();
        float* op = out.data_ptr<float>();
        const U32 un = U32(n), un4 = un >> 2;
        if (__builtin_expect(n >= 30000000LL, 1)) {
            if (__builtin_expect(g_best < 0, 0)) g_best = tune_a100(xp, un, un4, op);
            launch(g_best, xp, un, un4, op);
        } else {
            k_ac_imm<512, 1, 4, 0, 4><<<108, 512>>>(xp, un, un4, op);
        }
        return;
    }
    out.fill_(x.to(at::kDouble).sum().item<double>());
}
"""

_MOD = load_inline(
    name="pmpp_w15_22_vecsum_a100_u1x4",
    cpp_sources="void vecsum_a100_u1x4(torch::Tensor x, torch::Tensor out);",
    cuda_sources=CUDA_SRC,
    functions=["vecsum_a100_u1x4"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)

def custom_kernel(data: input_t) -> output_t:
    inp, out = data
    _MOD.vecsum_a100_u1x4(inp, out)
    return out[0]
