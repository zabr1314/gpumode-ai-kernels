#!POPCORN leaderboard vectoradd_v3
"""H100 FP16 Vector Add #1 Strike (Wave 12C): 14-mode int32-indexed + L2::256B cold-L2 tuner.

Gap: PB 529.843 (hopper_tiles.py) vs #1 529.528 (+0.315 us); w11_22 scored 530.144 / 529.984.
Combines hopper_tiles.py's 32-bit int indexing & 128x4/256x2/256x1 pl+ef with w11_22's 512x1/1024x1 pl+ef/wt
and adds ld.global.L2::256B (without L1::no_allocate/evict_first, which hurt reads by +12-15 us on H100).
Two-stage 256 MiB cold-L2 interleaved shootout (all 14 x 2 rd -> top 6 x 12 rd, trimmed mean).
Default queue only.
"""
from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
__device__ __forceinline__ unsigned plus2(unsigned a, unsigned b) {
    unsigned c;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
    return c;
}
__device__ __forceinline__ uint4 plus8(uint4 a, uint4 b) {
    return make_uint4(plus2(a.x, b.x), plus2(a.y, b.y), plus2(a.z, b.z), plus2(a.w, b.w));
}
// LD: 0=plain, 1=cv, 2=L2::256B
template<int LD> __device__ __forceinline__ uint4 rvec(const uint4* p) {
    if constexpr (LD == 0) return *p;
    uint4 v;
    if constexpr (LD == 1) {
        asm("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm("ld.global.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
            : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#else
        v = *p;
#endif
    }
    return v;
}
// ST: 0=plain, 1=evict_first, 2=wt
template<int ST> __device__ __forceinline__ void wvec(uint4* p, uint4 v, uint64_t pol) {
    if constexpr (ST == 0) *p = v;
    else if constexpr (ST == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
        (void)pol; *p = v;
#endif
    } else {
        (void)pol;
        asm volatile("st.global.wt.v4.u32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
    }
}
template<int NT, int I, int LD, int ST, int MB>
__global__ void __launch_bounds__(NT, MB)
addtile(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ c) {
    uint64_t pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (ST == 1)
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    const int base = int(blockIdx.x) * (NT * I) + int(threadIdx.x);
    uint4 u[I], v[I];
    #pragma unroll
    for (int k = 0; k < I; ++k) u[k] = rvec<LD>(a + base + k * NT);
    #pragma unroll
    for (int k = 0; k < I; ++k) v[k] = rvec<LD>(b + base + k * NT);
    #pragma unroll
    for (int k = 0; k < I; ++k) wvec<ST>(c + base + k * NT, plus8(u[k], v[k]), pol);
}
// Interleaved load-add-store variant (reduces live regs / hides latency differently)
template<int NT, int I, int LD, int ST, int MB>
__global__ void __launch_bounds__(NT, MB)
addtile_il(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ c) {
    uint64_t pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (ST == 1)
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    const int base = int(blockIdx.x) * (NT * I) + int(threadIdx.x);
    #pragma unroll
    for (int k = 0; k < I; ++k) {
        uint4 u = rvec<LD>(a + base + k * NT);
        uint4 v = rvec<LD>(b + base + k * NT);
        wvec<ST>(c + base + k * NT, plus8(u, v), pol);
    }
}

constexpr int NM = 14;
static void launch(int m, const uint4* a, const uint4* b, uint4* c, unsigned n8) {
    switch (m) {
        case 0:  addtile<512,  1, 0, 1, 2><<<n8/512,  512>>>(a, b, c); break; // 512x1 pl+ef mb2
        case 1:  addtile<512,  1, 0, 2, 2><<<n8/512,  512>>>(a, b, c); break; // 512x1 pl+wt mb2
        case 2:  addtile<512,  1, 2, 1, 2><<<n8/512,  512>>>(a, b, c); break; // 512x1 256B+ef mb2
        case 3:  addtile<512,  1, 2, 2, 2><<<n8/512,  512>>>(a, b, c); break; // 512x1 256B+wt mb2
        case 4:  addtile<512,  1, 0, 1, 4><<<n8/512,  512>>>(a, b, c); break; // 512x1 pl+ef mb4
        case 5:  addtile<512,  1, 0, 0, 2><<<n8/512,  512>>>(a, b, c); break; // 512x1 pl+pl mb2
        case 6:  addtile<256,  1, 0, 1, 4><<<n8/256,  256>>>(a, b, c); break; // 256x1 pl+ef mb4
        case 7:  addtile<256,  1, 2, 1, 4><<<n8/256,  256>>>(a, b, c); break; // 256x1 256B+ef mb4
        case 8:  addtile<256,  2, 0, 1, 4><<<n8/512,  256>>>(a, b, c); break; // 256x2 pl+ef mb4
        case 9:  addtile<256,  2, 2, 1, 4><<<n8/512,  256>>>(a, b, c); break; // 256x2 256B+ef mb4
        case 10: addtile<256,  2, 1, 2, 4><<<n8/512,  256>>>(a, b, c); break; // 256x2 cv+wt mb4
        case 11: addtile<128,  4, 0, 1, 4><<<n8/512,  128>>>(a, b, c); break; // 128x4 pl+ef mb4
        case 12: addtile<1024, 1, 0, 1, 2><<<n8/1024,1024>>>(a, b, c); break; // 1024x1 pl+ef mb2
        case 13: addtile_il<256, 2, 0, 1, 4><<<n8/512,256>>>(a, b, c); break; // 256x2 il pl+ef mb4
    }
}

static int g_dev = -1;
static int g_best = -1;

static int tune(const uint4* a, const uint4* b, uint4* c, unsigned n8) {
    void* fl = nullptr; constexpr size_t FB = 256ULL << 20;
    if (cudaMalloc(&fl, FB) != cudaSuccess) { fl = nullptr; cudaGetLastError(); }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int m = 0; m < NM; ++m) launch(m, a, b, c, n8);
    cudaDeviceSynchronize();
    struct R { int m; float t; };
    std::vector<R> s1(NM);
    for (int m = 0; m < NM; ++m) s1[m] = {m, 0.f};
    for (int r = 0; r < 2; ++r) {
        for (int idx = 0; idx < NM; ++idx) {
            int m = (r & 1) ? (NM - 1 - idx) : idx;
            if (fl) cudaMemsetAsync(fl, 42 + r, FB, 0);
            cudaEventRecord(e0, 0); launch(m, a, b, c, n8); cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); s1[m].t += ms;
        }
    }
    std::sort(s1.begin(), s1.end(), [](auto& x, auto& y){ return x.t < y.t; });
    int k = 6;
    std::vector<float> ts[6];
    for (int r = 0; r < 12; ++r) {
        for (int j = 0; j < k; ++j) {
            int i = (r & 1) ? (k - 1 - j) : j;
            if (fl) cudaMemsetAsync(fl, 100 + r, FB, 0);
            cudaEventRecord(e0, 0); launch(s1[i].m, a, b, c, n8); cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ts[i].push_back(ms);
        }
    }
    int best = s1[0].m; float bsc = 1e30f;
    for (int i = 0; i < k; ++i) {
        std::sort(ts[i].begin(), ts[i].end());
        float sc = 0.f; for (int r = 2; r < 10; ++r) sc += ts[i][r];
        if (sc < bsc) { bsc = sc; best = s1[i].m; }
    }
    if (fl) cudaFree(fl); cudaEventDestroy(e0); cudaEventDestroy(e1);
    return best;
}
} // namespace

torch::Tensor vadd_h100_14m(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
    const int64_t n = A.numel();
    if (__builtin_expect(
        n >= 8192 && n < (1LL << 31) && (n & 8191) == 0 &&
        A.is_cuda() && B.is_cuda() && C.is_cuda() &&
        A.device() == B.device() && A.device() == C.device() &&
        A.scalar_type() == at::kHalf && B.scalar_type() == at::kHalf && C.scalar_type() == at::kHalf &&
        A.is_contiguous() && B.is_contiguous() && C.is_contiguous() &&
        !A.is_neg() && !B.is_neg() && !C.is_neg(), 1)) {
        const auto* pa = reinterpret_cast<const uint4*>(A.data_ptr<at::Half>());
        const auto* pb = reinterpret_cast<const uint4*>(B.data_ptr<at::Half>());
        auto* pc = reinterpret_cast<uint4*>(C.data_ptr<at::Half>());
        if (__builtin_expect(((uintptr_t(pa) | uintptr_t(pb) | uintptr_t(pc)) & 15ULL) == 0ULL, 1)) {
            const c10::cuda::CUDAGuard guard(A.device());
            const int dev = A.get_device();
            if (__builtin_expect(g_dev != dev, 0)) { g_dev = dev; g_best = -1; }
            const unsigned n8 = unsigned(n >> 3);
            if (__builtin_expect(n >= (1LL << 25), 1)) {
                if (__builtin_expect(g_best < 0, 0)) g_best = tune(pa, pb, pc, n8);
                launch(g_best, pa, pb, pc, n8);
            } else {
                addtile<512, 1, 0, 1, 2><<<n8 / 512, 512>>>(pa, pb, pc);
            }
            return C;
        }
    }
    return torch::add_out(C, A, B);
}
"""

_MOD = load_inline(
    name="pmpp_w12_18_vadd_h100_14m",
    cpp_sources="torch::Tensor vadd_h100_14m(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
    cuda_sources=CUDA,
    functions=["vadd_h100_14m"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)

def custom_kernel(data: input_t) -> output_t:
    return _MOD.vadd_h100_14m(data[0], data[1], data[2])
