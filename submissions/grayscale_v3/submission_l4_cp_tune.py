#!POPCORN leaderboard grayscale_v3
"""L4 Grayscale #1 Strike (Wave 12B): self-tuning cp.async.cg low-grid GDDR6 burst (48-96 KiB).

Unlocked by w12_07 (#986646):
  - cp 256 U4 g12 pl = 16331.4 us (min=16326.7, -163.9 us vs PB 16495.3, #1=16216.1!)
  - cp 256 U4 g16 pl = 16335.2 us (min=16320.5)
  - L4 stays at 2040 MHz / 61.98 W (< 72 W TDP) -> ZERO thermal throttle from self-tuning!
Extends w12_07 to U in {4, 6, 8} (48-96 KiB SMEM), g in {6, 8, 10, 12, 14, 16, 18},
PF in {cg, cg.L2::256B, ca}, ST in {pl, ef, cs}, OCC in {1, 2}, 512T U2/U4, and 2-stage
double-buffered pipeline (PIPE=1, wait_group 1).
Full arbitrary-size handling + non-L4 direct fallback. Default queue only.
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
__device__ __forceinline__ uint64_t mk_ef() {
    uint64_t p = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
#endif
    return p;
}
// PF: 0=cg, 1=cg.L2::256B, 2=ca
template<int PF>
__device__ __forceinline__ void cp16(void* dst, const void* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if constexpr (PF == 0)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(a), "l"(src) : "memory");
    else if constexpr (PF == 1)
        asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;" :: "r"(a), "l"(src) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(a), "l"(src) : "memory");
#else
    *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
#endif
}
// ST: 0=pl, 1=ef, 2=cs, 3=wt
template<int ST>
__device__ __forceinline__ void stf4(float4* p, float4 v, uint64_t ef) {
    if constexpr (ST == 0) *p = v;
    else if constexpr (ST == 1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                     :: "l"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w),"l"(ef) : "memory");
#else
        (void)ef; *p = v;
#endif
    } else if constexpr (ST == 2) {
        (void)ef;
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w) : "memory");
    } else {
        (void)ef;
        asm volatile("st.global.wt.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p),"f"(v.x),"f"(v.y),"f"(v.z),"f"(v.w) : "memory");
    }
}
__device__ __forceinline__ float gf(float r, float g, float b) {
    return fmaf(r, 0.2989f, fmaf(g, 0.5870f, b * 0.1140f));
}
__device__ __forceinline__ float4 gf4(float4 a, float4 b, float4 c) {
    return make_float4(gf(a.x,a.y,a.z), gf(a.w,b.x,b.y), gf(b.z,b.w,c.x), gf(c.y,c.z,c.w));
}

template<int NT, int U, int OCC, int PF, int ST, int PIPE>
__global__ void __launch_bounds__(NT, OCC)
k_gray_cp(const float* __restrict__ rgb, float* __restrict__ out, size_t n_pix) {
    extern __shared__ __align__(16) float4 sm[];
    const int tid = threadIdx.x;
    const uint64_t ef = (ST == 1) ? mk_ef() : 0ull;
    const float4* __restrict__ rgb4 = reinterpret_cast<const float4*>(rgb);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(out);

    const size_t n_pix4 = n_pix >> 2;
    constexpr size_t TP = size_t(NT) * U;
    constexpr int STRIDE = 3 * NT * U;
    const size_t nt = n_pix4 / TP;

    const size_t q = nt / gridDim.x, r = nt % gridDim.x;
    const size_t t0 = size_t(blockIdx.x) * q + (size_t(blockIdx.x) < r ? size_t(blockIdx.x) : r);
    const size_t t1 = t0 + q + (size_t(blockIdx.x) < r ? 1ULL : 0ULL);

    if (t0 < t1) {
        if constexpr (PIPE == 0) {
            for (size_t t = t0; t < t1; ++t) {
                const size_t bp = t * TP;
                const float4* src = rgb4 + bp * 3;
                #pragma unroll
                for (int k = 0; k < 3 * U; ++k) cp16<PF>(&sm[tid + k * NT], src + tid + k * NT);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
#endif
                __syncthreads();
                float4 y[U];
                #pragma unroll
                for (int u = 0; u < U; ++u) {
                    int si = (u * NT + tid) * 3;
                    y[u] = gf4(sm[si], sm[si + 1], sm[si + 2]);
                }
                __syncthreads();
                #pragma unroll
                for (int u = 0; u < U; ++u) stf4<ST>(out4 + bp + u * NT + tid, y[u], ef);
                __syncthreads();
            }
        } else {
            int buf = 0;
            {
                const float4* src = rgb4 + (t0 * TP) * 3;
                float4* dst = sm;
                #pragma unroll
                for (int k = 0; k < 3 * U; ++k) cp16<PF>(&dst[tid + k * NT], src + tid + k * NT);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group;" ::: "memory");
#endif
            }
            for (size_t t = t0; t + 1 < t1; ++t) {
                const int nb = buf ^ 1;
                const float4* nsrc = rgb4 + ((t + 1) * TP) * 3;
                float4* ndst = sm + nb * STRIDE;
                #pragma unroll
                for (int k = 0; k < 3 * U; ++k) cp16<PF>(&ndst[tid + k * NT], nsrc + tid + k * NT);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
                asm volatile("cp.async.commit_group; cp.async.wait_group 1;" ::: "memory");
#endif
                __syncthreads();
                const float4* cur = sm + buf * STRIDE;
                const size_t bp = t * TP;
                float4 y[U];
                #pragma unroll
                for (int u = 0; u < U; ++u) {
                    int si = (u * NT + tid) * 3;
                    y[u] = gf4(cur[si], cur[si + 1], cur[si + 2]);
                }
                __syncthreads();
                #pragma unroll
                for (int u = 0; u < U; ++u) stf4<ST>(out4 + bp + u * NT + tid, y[u], ef);
                buf = nb;
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
            __syncthreads();
            const float4* cur = sm + buf * STRIDE;
            const size_t bp = (t1 - 1) * TP;
            #pragma unroll
            for (int u = 0; u < U; ++u) {
                int si = (u * NT + tid) * 3;
                stf4<ST>(out4 + bp + u * NT + tid, gf4(cur[si], cur[si + 1], cur[si + 2]), ef);
            }
        }
    }

    if (blockIdx.x == 0) {
        const size_t done_pix = nt * TP * 4;
        for (size_t p = done_pix + tid; p < n_pix; p += NT) {
            size_t r0 = p * 3;
            out[p] = gf(rgb[r0], rgb[r0 + 1], rgb[r0 + 2]);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_gray_direct(const float* __restrict__ rgb, float* __restrict__ out, size_t n_pix) {
    __shared__ float4 s[768];
    const uint64_t ef = mk_ef();
    const size_t bp = size_t(blockIdx.x) * 1024ULL;
    const int tid = threadIdx.x;
    if (bp + 1024ULL <= n_pix) {
        const float4* rgb4 = reinterpret_cast<const float4*>(rgb + bp * 3ULL);
        float4* out4 = reinterpret_cast<float4*>(out + bp);
        s[tid] = rgb4[tid]; s[tid + 256] = rgb4[tid + 256]; s[tid + 512] = rgb4[tid + 512];
        __syncthreads();
        int si = tid * 3;
        stf4<1>(out4 + tid, gf4(s[si], s[si + 1], s[si + 2]), ef);
    } else {
        for (int k = 0; k < 4; ++k) {
            size_t p = bp + tid + size_t(k) * 256ULL;
            if (p < n_pix) out[p] = gf(rgb[3*p], rgb[3*p+1], rgb[3*p+2]);
        }
    }
}

struct Cfg { int nt, u, g, kind; size_t sm; };
static const Cfg kCfgs[] = {
    // 256 U4 (48 KiB) PF=cg ST=pl across g
    {256, 4,  8, 0, 49152}, {256, 4, 10, 0, 49152}, {256, 4, 12, 0, 49152}, {256, 4, 14, 0, 49152}, {256, 4, 16, 0, 49152},
    // 256 U4 occ=2 (96 KiB/SM)
    {256, 4, 12, 1, 49152}, {256, 4, 16, 1, 49152}, {256, 4, 24, 1, 49152},
    // 256 U4 cg.L2::256B & ca & ST=ef/cs
    {256, 4, 12, 2, 49152}, {256, 4, 16, 2, 49152},
    {256, 4, 12, 3, 49152}, {256, 4, 12, 4, 49152}, {256, 4, 12, 5, 49152},
    // 256 U6 (72 KiB) & U8 (96 KiB)
    {256, 6,  8, 6, 73728}, {256, 6, 12, 6, 73728},
    {256, 8,  6, 7, 98304}, {256, 8,  8, 7, 98304}, {256, 8, 12, 7, 98304}, {256, 8, 16, 7, 98304},
    {256, 8, 12, 8, 98304}, // U8 cg.L2::256B pl
    {256, 8, 12, 9, 98304}, // U8 cg ef
    // 2-stage pipeline (2 x 48 KiB = 96 KiB) & (2 x 24 KiB = 48 KiB)
    {256, 4, 12, 10, 98304}, {256, 4, 16, 10, 98304}, {256, 2, 12, 11, 49152}, {256, 2, 24, 11, 49152},
    // 512 U2 (48 KiB) & U4 (96 KiB)
    {512, 2, 12, 12, 49152}, {512, 4, 12, 13, 98304},
};
constexpr int NCFG = sizeof(kCfgs) / sizeof(kCfgs[0]);

static bool set_attr_once(void* fn, size_t sm) {
    if (sm <= 49152) return true;
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, sm) == cudaSuccess;
}

static void launch_cfg(int m, const float* rgb, float* out, size_t n_pix) {
    const auto& c = kCfgs[m];
    switch (c.kind) {
        case 0:  k_gray_cp<256,4,1,0,0,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 1:  k_gray_cp<256,4,2,0,0,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 2:  k_gray_cp<256,4,1,1,0,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 3:  k_gray_cp<256,4,1,2,0,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 4:  k_gray_cp<256,4,1,0,1,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 5:  k_gray_cp<256,4,1,0,2,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 6:  k_gray_cp<256,6,1,0,0,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 7:  k_gray_cp<256,8,1,0,0,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 8:  k_gray_cp<256,8,1,1,0,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 9:  k_gray_cp<256,8,1,0,1,0><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 10: k_gray_cp<256,4,1,0,0,1><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 11: k_gray_cp<256,2,1,0,0,1><<<c.g,256,c.sm>>>(rgb,out,n_pix); break;
        case 12: k_gray_cp<512,2,1,0,0,0><<<c.g,512,c.sm>>>(rgb,out,n_pix); break;
        case 13: k_gray_cp<512,4,1,0,0,0><<<c.g,512,c.sm>>>(rgb,out,n_pix); break;
    }
}

struct State {
    int dev = -1, maj = 0, minr = 0, optin = 49152, best = -1;
};
static State g_st;

static void init_dev(int dev) {
    if (g_st.dev == dev) return;
    g_st.dev = dev; g_st.best = -1;
    cudaDeviceGetAttribute(&g_st.maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&g_st.minr, cudaDevAttrComputeCapabilityMinor, dev);
    cudaDeviceGetAttribute(&g_st.optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
    set_attr_once((void*)k_gray_cp<256,6,1,0,0,0>, 73728);
    set_attr_once((void*)k_gray_cp<256,8,1,0,0,0>, 98304);
    set_attr_once((void*)k_gray_cp<256,8,1,1,0,0>, 98304);
    set_attr_once((void*)k_gray_cp<256,8,1,0,1,0>, 98304);
    set_attr_once((void*)k_gray_cp<256,4,1,0,0,1>, 98304);
    set_attr_once((void*)k_gray_cp<512,4,1,0,0,0>, 98304);
    cudaGetLastError();
}

static int tune_l4(const float* rgb, float* out, size_t n_pix) {
    void* fl = nullptr; constexpr size_t FB = 128ULL << 20;
    if (cudaMalloc(&fl, FB) != cudaSuccess) { fl = nullptr; cudaGetLastError(); }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    struct R { int m; float t; };
    std::vector<R> s1;
    for (int m = 0; m < NCFG; ++m) {
        if ((int)kCfgs[m].sm > g_st.optin) continue;
        launch_cfg(m, rgb, out, n_pix);
        if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); continue; }
        float best_ms = 1e9f;
        for (int r = 0; r < 2; ++r) {
            if (fl) cudaMemsetAsync(fl, 42 + r, FB, 0);
            cudaEventRecord(e0, 0); launch_cfg(m, rgb, out, n_pix); cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
            if (ms < best_ms) best_ms = ms;
        }
        s1.push_back({m, best_ms});
    }
    if (s1.empty()) { if (fl) cudaFree(fl); cudaEventDestroy(e0); cudaEventDestroy(e1); return 2; }
    std::sort(s1.begin(), s1.end(), [](auto& a, auto& b){ return a.t < b.t; });
    int k = std::min<int>(6, s1.size());
    std::vector<float> ts[6];
    for (int r = 0; r < 4; ++r) {
        for (int j = 0; j < k; ++j) {
            int i = (r & 1) ? (k - 1 - j) : j;
            if (fl) cudaMemsetAsync(fl, 100 + r, FB, 0);
            cudaEventRecord(e0, 0); launch_cfg(s1[i].m, rgb, out, n_pix); cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ts[i].push_back(ms);
        }
    }
    int best_m = s1[0].m; float best_sc = 1e30f;
    for (int i = 0; i < k; ++i) {
        std::sort(ts[i].begin(), ts[i].end());
        float sc = ts[i][1] + ts[i][2];
        if (sc < best_sc) { best_sc = sc; best_m = s1[i].m; }
    }
    if (fl) cudaFree(fl); cudaEventDestroy(e0); cudaEventDestroy(e1);
    return best_m;
}
} // namespace

void gray_l4_cp_run(torch::Tensor rgb, torch::Tensor out) {
    const c10::cuda::CUDAGuard guard(rgb.device());
    init_dev(rgb.get_device());
    const size_t n_pix = (size_t)out.numel();
    if (n_pix == 0) return;
    const float* rp = rgb.data_ptr<float>();
    float* op = out.data_ptr<float>();
    if (g_st.maj == 8 && g_st.minr == 9 && n_pix >= 65536ULL) {
        if (g_st.best < 0 && n_pix >= (1ULL << 26)) g_st.best = tune_l4(rp, op, n_pix);
        int m = (g_st.best >= 0) ? g_st.best : 2;
        launch_cfg(m, rp, op, n_pix);
    } else {
        unsigned blks = unsigned((n_pix + 1023ULL) / 1024ULL);
        k_gray_direct<<<blks, 256>>>(rp, op, n_pix);
    }
}
"""

_MOD = load_inline(
    name="pmpp_w12_10_gray_l4_cp_tune",
    cpp_sources="void gray_l4_cp_run(torch::Tensor rgb, torch::Tensor out);",
    cuda_sources=CUDA_SRC,
    functions=["gray_l4_cp_run"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)

def custom_kernel(data: input_t) -> output_t:
    rgb, out = data
    n = out.numel()
    if (rgb.is_cuda and rgb.device == out.device and rgb.dtype == out.dtype == torch.float32
            and n > 0 and rgb.shape == (*out.shape, 3)
            and rgb.is_contiguous() and out.is_contiguous()
            and ((rgb.data_ptr() | out.data_ptr()) & 15) == 0
            and not rgb.is_neg() and not out.is_neg()):
        _MOD.gray_l4_cp_run(rgb, out)
        return out
    res = (rgb * rgb.new_tensor([0.2989, 0.5870, 0.1140])).sum(-1)
    return out.copy_(res)
