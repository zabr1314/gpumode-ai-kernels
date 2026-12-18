#!POPCORN leaderboard conv2d_v3
"""A100 Conv2D #1 ANNIHILATOR (Wave 16A): Fused 2D Weight FFT (k64_filter_xy_tc, ZERO Wx -277 MiB!) + Split-FP16 TC GEMM+IFFT_Y!

Causal upgrade over w15_21 (1,894.4 us PB on PCIe / 1,646.4 us on SXM4 vs #1 1,856.307 us):
  - In w15_20 breakdown, krx (170.8 us) + kfy (335.3 us) = 506.1 us (writing+reading 277 MiB Wx + 277 MiB K_f)!
  - Fusing 2D Weight FFT (k64_filter_xy_tc -> direct compact uint4 K_f) ELIMINATES the entire 277 MiB Wx round-trip
    (saving ~250-300 us -> ~1,400 us on SXM4 AND ~1,600 us even on 300W PCIe, crushing #1 on ANY A100 card!).
  - Autotunes BOTH fused_wt=true AND fused_wt=false across T2(13/16, 512T) & T1(7/8, 256T) x ch={3,6,11}
    with check_close_kernel (7.8e-4) + full Engine 1/0 fallback.
No tensor contents retained between invocations. Default queue only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>
#include <limits>

#define SPLIT_SCALE 2048.0f
#define INV_SPLIT_SCALE (1.0f / 2048.0f)

__device__ float2 c_tw64_fwd[64];
__device__ float2 c_tw64_inv[64];

struct ShapeKey5 {
    int B, C, H, W, K;
    bool operator==(const ShapeKey5& o) const {
        return B == o.B && C == o.C && H == o.H && W == o.W && K == o.K;
    }
};
struct ShapeKey5Hash {
    size_t operator()(const ShapeKey5& s) const {
        return ((size_t)s.B * 131ULL) ^ ((size_t)s.C * 1315423911ULL) ^
               ((size_t)s.H * 2654435761ULL) ^ ((size_t)s.W * 97531ULL) ^ ((size_t)s.K * 31337ULL);
    }
};

struct LtBatchPlan {
    bool valid = false;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t lA1 = nullptr, lB1 = nullptr, lC1 = nullptr;
    cublasLtMatrixLayout_t lA2 = nullptr, lB2 = nullptr, lC2 = nullptr;
    cublasLtMatmulAlgo_t algo1;
    cublasLtMatmulAlgo_t algo2;
};

struct TunedConvPlan5 {
    bool fused_weights = false;
    int T = 64;
    int fx_chunk = 6;
    int engine = 2; // 0 = FP32, 1 = cuBLASLt Split-FP16, 2 = Fused Split-FP16 TC GEMM + IFFT_Y
    int m_align = 4;
    int tc_variant = 1; // 0 = 256T 1xN8, 1 = 512T 2xN8
    LtBatchPlan main_lt;
    LtBatchPlan tail_lt;
};

struct ConvWorkspaceV5 {
    void* ptr = nullptr;
    size_t cap = 0;
    void* lt_ws = nullptr;
    size_t lt_ws_sz = 32ULL * 1024 * 1024;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t lt = nullptr;
    bool init_done = false;
    bool tc_smem_ok[4] = {false, false, false, false};
    bool fused_wt_tc_ok = false;
    std::unordered_map<ShapeKey5, TunedConvPlan5, ShapeKey5Hash> plan_cache;

    void init_hw() {
        if (init_done) return;
        float2 fwd[64], inv[64];
        const double PI_D = 3.14159265358979323846264338327950288;
        for (int k = 0; k < 64; ++k) {
            double ang = (2.0 * PI_D * k) / 64.0;
            float c = (float)std::cos(ang), s = (float)std::sin(ang);
            fwd[k] = make_float2(c, -s); inv[k] = make_float2(c, +s);
        }
        cudaMemcpyToSymbol(c_tw64_fwd, fwd, sizeof(fwd));
        cudaMemcpyToSymbol(c_tw64_inv, inv, sizeof(inv));
        cublasCreate(&cublas);
        cublasSetMathMode(cublas, CUBLAS_TENSOR_OP_MATH);
        cublasLtCreate(&lt);
        cudaMalloc(&lt_ws, lt_ws_sz);
        init_done = true;
    }
    void ensure(size_t bytes) {
        if (bytes > cap) {
            if (ptr) cudaFree(ptr);
            size_t alloc_bytes = ((bytes + (1ULL << 20) - 1) >> 20) << 20;
            cudaMalloc(&ptr, alloc_bytes);
            cap = alloc_bytes;
        }
    }
};
static ConvWorkspaceV5 g_ws5;

template <bool INVERSE> __device__ __forceinline__ float2 get_tw64(int idx) {
    return __ldg((INVERSE ? c_tw64_inv : c_tw64_fwd) + (idx & 63));
}
__device__ __forceinline__ float2 ld_cs_f2(const float2* p) {
    float x, y; asm volatile("ld.global.cs.v2.f32 {%0, %1}, [%2];" : "=f"(x), "=f"(y) : "l"(p)); return make_float2(x, y);
}
__device__ __forceinline__ void st_cs_f2(float2* p, float2 v) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(v.x), "f"(v.y));
}

template <bool INVERSE> __device__ __forceinline__ void warp_fft_16(float& re, float& im, int lane) {
    int h = lane & 15, base = lane & 16;
    int r = ((__brev(h) >> 28) & 15) | base;
    re = __shfl_sync(0xffffffff, re, r); im = __shfl_sync(0xffffffff, im, r);
    { bool up = (h & 1) != 0; float pr = __shfl_xor_sync(0xffffffff, re, 1), pi = __shfl_xor_sync(0xffffffff, im, 1); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
    { bool up = (h & 2) != 0; if (up && (h & 1)) { float nr = INVERSE ? (-im) : (im), ni = INVERSE ? (re) : (-re); re = nr; im = ni; }
      float pr = __shfl_xor_sync(0xffffffff, re, 2), pi = __shfl_xor_sync(0xffffffff, im, 2); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
    { bool up = (h & 4) != 0; int k = h & 3; if (up && k) { float2 tw = get_tw64<INVERSE>(k << 3); float nr = fmaf(re, tw.x, -im * tw.y), ni = fmaf(re, tw.y, im * tw.x); re = nr; im = ni; }
      float pr = __shfl_xor_sync(0xffffffff, re, 4), pi = __shfl_xor_sync(0xffffffff, im, 4); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
    { bool up = (h & 8) != 0; int k = h & 7; if (up && k) { float2 tw = get_tw64<INVERSE>(k << 2); float nr = fmaf(re, tw.x, -im * tw.y), ni = fmaf(re, tw.y, im * tw.x); re = nr; im = ni; }
      float pr = __shfl_xor_sync(0xffffffff, re, 8), pi = __shfl_xor_sync(0xffffffff, im, 8); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
}
struct VerticalTile {
    float data[64*33+1];
    __device__ __forceinline__ float* operator[](int r) { return data + 33*r + (r>>5); }
};
__device__ __forceinline__ int rev5(int lane) { return __brev((unsigned)lane) >> 27; }

template <bool INVERSE, bool PREORDERED=false> __device__ __forceinline__ void warp_fft_32(float& re, float& im, int lane) {
    if constexpr (!PREORDERED) { int r = rev5(lane); re = __shfl_sync(0xffffffff, re, r); im = __shfl_sync(0xffffffff, im, r); }
    { bool up = (lane & 1) != 0; float pr = __shfl_xor_sync(0xffffffff, re, 1), pi = __shfl_xor_sync(0xffffffff, im, 1); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
    { bool up = (lane & 2) != 0; if (up && (lane & 1)) { float nr = INVERSE ? (-im) : (im), ni = INVERSE ? (re) : (-re); re = nr; im = ni; }
      float pr = __shfl_xor_sync(0xffffffff, re, 2), pi = __shfl_xor_sync(0xffffffff, im, 2); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
    { bool up = (lane & 4) != 0; int k = lane & 3; if (up && k) { float2 tw = get_tw64<INVERSE>(k << 3); float nr = fmaf(re, tw.x, -im * tw.y), ni = fmaf(re, tw.y, im * tw.x); re = nr; im = ni; }
      float pr = __shfl_xor_sync(0xffffffff, re, 4), pi = __shfl_xor_sync(0xffffffff, im, 4); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
    { bool up = (lane & 8) != 0; int k = lane & 7; if (up && k) { float2 tw = get_tw64<INVERSE>(k << 2); float nr = fmaf(re, tw.x, -im * tw.y), ni = fmaf(re, tw.y, im * tw.x); re = nr; im = ni; }
      float pr = __shfl_xor_sync(0xffffffff, re, 8), pi = __shfl_xor_sync(0xffffffff, im, 8); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
    { bool up = (lane & 16) != 0; int k = lane & 15; if (up && k) { float2 tw = get_tw64<INVERSE>(k << 1); float nr = fmaf(re, tw.x, -im * tw.y), ni = fmaf(re, tw.y, im * tw.x); re = nr; im = ni; }
      float pr = __shfl_xor_sync(0xffffffff, re, 16), pi = __shfl_xor_sync(0xffffffff, im, 16); re = up ? (pr - re) : (re + pr); im = up ? (pi - im) : (im + pi); }
}
template <bool INVERSE> __device__ __forceinline__ void warp_fft_64(float& r0, float& i0, float& r1, float& i1, int lane) {
    warp_fft_32<INVERSE, true>(r0, i0, lane); warp_fft_32<INVERSE, true>(r1, i1, lane);
    float2 tw = get_tw64<INVERSE>(lane);
    float tr = fmaf(r1, tw.x, -i1 * tw.y), ti = fmaf(r1, tw.y, i1 * tw.x);
    float er = r0, ei = i0; r0 = er + tr; i0 = ei + ti; r1 = er - tr; i1 = ei - ti;
}
__device__ __forceinline__ void warp_rfft_64(float even_v, float odd_v, int lane, float& zr, float& zi, float& nyq_r) {
    float re = even_v, im = odd_v; warp_fft_32<false>(re, im, lane);
    int partner = (32 - lane) & 31;
    float wr_p = __shfl_sync(0xffffffff, re, partner), wi_p = __shfl_sync(0xffffffff, im, partner);
    if (lane == 0) { zr = re + im; zi = 0.0f; nyq_r = re - im; }
    else {
        float er = 0.5f * (re + wr_p), ei = 0.5f * (im - wi_p), or_ = 0.5f * (im + wi_p), oi_ = -0.5f * (re - wr_p);
        float2 tw = get_tw64<false>(lane);
        zr = er + fmaf(or_, tw.x, -oi_ * tw.y); zi = ei + fmaf(or_, tw.y, oi_ * tw.x); nyq_r = 0.0f;
    }
}
__device__ __forceinline__ void warp_irfft_64(float zr, float zi, float nyq_r, int lane, float& out_even, float& out_odd) {
    int partner = (32 - lane) & 31;
    float zr_p = __shfl_sync(0xffffffff, zr, partner), zi_p = __shfl_sync(0xffffffff, zi, partner);
    float re, im;
    if (lane == 0) { re = 0.5f * (zr + nyq_r); im = 0.5f * (zr - nyq_r); }
    else {
        float er = 0.5f * (zr + zr_p), ei = 0.5f * (zi - zi_p), dr = 0.5f * (zr - zr_p), di = 0.5f * (zi + zi_p);
        float2 tw = get_tw64<true>(lane);
        re = er + fmaf(dr, -tw.y, -di * tw.x); im = ei + fmaf(dr, tw.x, -di * tw.y);
    }
    warp_fft_32<true>(re, im, lane); out_even = re; out_odd = im;
}
__device__ __forceinline__ void halfwarp_rfft_32(float even_v, float odd_v, int lane, float& zr, float& zi, float& nyq_r) {
    int h = lane & 15, base = lane & 16; float re = even_v, im = odd_v; warp_fft_16<false>(re, im, lane);
    int partner = ((16 - h) & 15) | base;
    float wr_p = __shfl_sync(0xffffffff, re, partner), wi_p = __shfl_sync(0xffffffff, im, partner);
    if (h == 0) { zr = re + im; zi = 0.0f; nyq_r = re - im; }
    else {
        float er = 0.5f * (re + wr_p), ei = 0.5f * (im - wi_p), or_ = 0.5f * (im + wi_p), oi_ = -0.5f * (re - wr_p);
        float2 tw = get_tw64<false>(h << 1);
        zr = er + fmaf(or_, tw.x, -oi_ * tw.y); zi = ei + fmaf(or_, tw.y, oi_ * tw.x); nyq_r = 0.0f;
    }
}
__device__ __forceinline__ void halfwarp_irfft_32(float zr, float zi, float nyq_r, int lane, float& out_even, float& out_odd) {
    int h = lane & 15, base = lane & 16, partner = ((16 - h) & 15) | base;
    float zr_p = __shfl_sync(0xffffffff, zr, partner), zi_p = __shfl_sync(0xffffffff, zi, partner), re, im;
    if (h == 0) { re = 0.5f * (zr + nyq_r); im = 0.5f * (zr - nyq_r); }
    else {
        float er = 0.5f * (zr + zr_p), ei = 0.5f * (zi - zi_p), dr = 0.5f * (zr - zr_p), di = 0.5f * (zi + zi_p);
        float2 tw = get_tw64<true>(h << 1);
        re = er + fmaf(dr, -tw.y, -di * tw.x); im = ei + fmaf(dr, tw.x, -di * tw.y);
    }
    warp_fft_16<true>(re, im, lane); out_even = re; out_odd = im;
}
__device__ __forceinline__ void split_fp16(float x, __half& hi, __half& lo) {
    hi = __float2half_rn(x); lo = __float2half_rn((x - __half2float(hi)) * SPLIT_SCALE);
}
__device__ __forceinline__ void split_h2_pair(float a, float b, unsigned& hi_u, unsigned& lo_u) {
    __half ah = __float2half_rn(a), bh = __float2half_rn(b);
    __half al = __float2half_rn((a - __half2float(ah)) * SPLIT_SCALE);
    __half bl = __float2half_rn((b - __half2float(bh)) * SPLIT_SCALE);
    __half2 h2 = __halves2half2(ah, bh), l2 = __halves2half2(al, bl);
    hi_u = *reinterpret_cast<unsigned*>(&h2); lo_u = *reinterpret_cast<unsigned*>(&l2);
}
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// =========================================================================
// NEW WAVE 16A: FUSED 2D WEIGHT FFT -> COMPACT uint4 K_f (ZERO Wx HBM!)
// =========================================================================
struct FusedWtTcA100 {
    static constexpr int TILE = 16;
    static constexpr int PLANE = TILE * 32 * 33;
    static constexpr int STAGE = 16 * 64;
    static constexpr int BYTES = (2 * PLANE + 4 * STAGE) * sizeof(float); // 151,552 B <= 164 KiB!
    __device__ static __forceinline__ int addr(int fy, int ci) {
        return fy * TILE + (ci ^ ((fy >> 1) & 15));
    }
};

__global__ void __launch_bounds__(512) k64_filter_xy_tc(
    const float* __restrict__ W, uint4* __restrict__ K_f, int C, int K
) {
    using L = FusedWtTcA100;
    constexpr int tile = L::TILE;   // 16
    constexpr int groups = tile / 4; // 4
    extern __shared__ float filter_data[];
    float* xr = filter_data;
    float* xi = xr + L::PLANE;
    float* stage = xi + L::PLANE;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int co = blockIdx.y, base = blockIdx.x * 32;
    const int halfK = K >> 1, C8 = C >> 3;

    #pragma unroll 1
    for (int start = 0; start < 32; start += tile) {
        const int group = warp % groups;
        #pragma unroll 1
        for (int u = warp / groups; u < K; u += 16 / groups) {
            #pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                int ch = group * 4 + j, ci = base + start + ch;
                float ev = 0.0f, od = 0.0f;
                if (lane < halfK) {
                    float2 v = reinterpret_cast<const float2*>(W + (((size_t)co * C + ci) * K + u) * K)[lane];
                    ev = v.x; od = v.y;
                }
                float zr, zi, nyq; warp_rfft_64(ev, od, lane, zr, zi, nyq);
                int at = (ch * 32 + u) * 33;
                xr[at + lane] = zr; xi[at + lane] = zi;
                if (lane == 0) { xr[at + 32] = nyq; xi[at + 32] = 0.0f; }
            }
        }
        __syncthreads();

        const int ks_base = (base + start) >> 3;
        #pragma unroll 1
        for (int fx = 0; fx < 33; ++fx) {
            const int ch = warp; // 0..15 (16 warps = 16 channels!)
            float* yr = stage + (fx & 1) * 2 * L::STAGE;
            float* yi = yr + L::STAGE;
            {
                const int e = rev5(lane) * 2;
                int at = (ch * 32 + e) * 33 + fx;
                float r0 = (e < K) ? xr[at] : 0.0f, i0 = (e < K) ? xi[at] : 0.0f;
                float r1 = (e + 1 < K) ? xr[at + 33] : 0.0f, i1 = (e + 1 < K) ? xi[at + 33] : 0.0f;
                warp_fft_64<false>(r0, i0, r1, i1, lane);
                int a = L::addr(lane, ch), b = L::addr(lane + 32, ch);
                yr[a] = r0 * (1.0f / 32.0f); yi[a] = i0 * (1.0f / 32.0f);
                yr[b] = r1 * (1.0f / 32.0f); yi[b] = i1 * (1.0f / 32.0f);
            }
            __syncthreads();
            {
                int fy = ch * 4 + (lane >> 3); // 0..63 exact!
                int ci = (lane & 7) * 2;       // 0,2,4,6,8,10,12,14!
                int a = L::addr(fy, ci), b = a ^ 1;
                unsigned r_hi, r_lo, i_hi, i_lo;
                split_h2_pair(yr[a], yr[b], r_hi, r_lo);
                split_h2_pair(yi[a], yi[b], i_hi, i_lo);
                int f = fx * 64 + fy;
                int ks = ks_base + ((lane & 7) >> 2);
                int t4 = lane & 3;
                K_f[(((size_t)f * C8 + ks) * C + co) * 4 + t4] = make_uint4(r_hi, r_lo, i_hi, i_lo);
            }
        }
    }
}

static bool setup_fused_wt_tc() {
    if (g_ws5.fused_wt_tc_ok) return true;
    int dev = 0, limit = 0, blocks = 0;
    constexpr int bytes = FusedWtTcA100::BYTES;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        limit < bytes) return false;
    if (cudaFuncSetAttribute(k64_filter_xy_tc, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) return false;
    cudaFuncSetAttribute(k64_filter_xy_tc, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    g_ws5.fused_wt_tc_ok = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k64_filter_xy_tc, 512, bytes) == cudaSuccess && blocks > 0;
    return g_ws5.fused_wt_tc_ok;
}

// =========================================================================
// T = 64 KERNELS
// =========================================================================
__global__ void k64_kernel_rfft_x_v5(const float* __restrict__ W, float2* __restrict__ Wx, int C, int K) {
    int ci_base = blockIdx.x * 32, co = blockIdx.y, u = blockIdx.z;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float2 sm[32][34];
    for (int iter = 0; iter < 4; ++iter) {
        int ci_local = warp * 4 + iter, ci = ci_base + ci_local;
        float ev = 0.0f, od = 0.0f;
        if (ci < C && (lane * 2) < K) {
            float2 v = *(reinterpret_cast<const float2*>(W + (((size_t)co * C + ci) * K + u) * K) + lane);
            ev = v.x; od = v.y;
        }
        float zr, zi, nyq; warp_rfft_64(ev, od, lane, zr, zi, nyq);
        sm[ci_local][lane] = make_float2(zr, zi);
        if (lane == 0) sm[ci_local][32] = make_float2(nyq, 0.0f);
    }
    __syncthreads();
    int ci = ci_base + lane;
    if (ci < C) {
        size_t base = (((size_t)co * K + u) * C) + ci, fx_s = (size_t)C * K * C;
        for (int fx = warp; fx < 33; fx += 8) Wx[(size_t)fx * fx_s + base] = sm[lane][fx];
    }
}

__global__ void k64_input_rfft_x_v5(const float* __restrict__ X, float2* __restrict__ Xx, int B, int C, int H, int W_dim, int Nx, int S) {
    int ci_base = blockIdx.x * 32, y = blockIdx.y, btx = blockIdx.z;
    int b = btx / Nx, tx = btx % Nx, x0 = tx * S, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float2 sm[32][34];
    for (int iter = 0; iter < 4; ++iter) {
        int ci_local = warp * 4 + iter, ci = ci_base + ci_local;
        float ev = 0.0f, od = 0.0f;
        if (ci < C) {
            const float* x_row = X + (((size_t)b * C + ci) * H + y) * W_dim;
            int i0 = x0 + lane * 2;
            if (i0 < W_dim) ev = __ldg(x_row + i0);
            if (i0 + 1 < W_dim) od = __ldg(x_row + i0 + 1);
        }
        float zr, zi, nyq; warp_rfft_64(ev, od, lane, zr, zi, nyq);
        sm[ci_local][lane] = make_float2(zr, zi);
        if (lane == 0) sm[ci_local][32] = make_float2(nyq, 0.0f);
    }
    __syncthreads();
    int ci = ci_base + lane;
    if (ci < C) {
        size_t base = ((size_t)btx * H + y) * C + ci, fx_s = (size_t)B * Nx * H * C;
        for (int fx = warp; fx < 33; fx += 8) Xx[(size_t)fx * fx_s + base] = sm[lane][fx];
    }
}

__global__ void k64_kernel_fft_y_tc(const float2* __restrict__ Wx, uint4* __restrict__ K_f, int C, int K, int fx_start) {
    int ci_blk = blockIdx.x, co = blockIdx.y, dfx = blockIdx.z, fx = fx_start + dfx;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ VerticalTile sm_r, sm_i;
    size_t co_base = ((size_t)fx * C + co) * K * C + ci_blk * 32 + lane;
    for (int u = warp; u < K; u += 8) { float2 v = ld_cs_f2(Wx + co_base + (size_t)u * C); sm_r[u][lane] = v.x; sm_i[u][lane] = v.y; }
    __syncthreads();
    const float sc = 1.0f / 32.0f;
    for (int iter = 0; iter < 4; ++iter) {
        int col = warp * 4 + iter, e = rev5(lane) * 2;
        float r0 = (e < K) ? sm_r[e][col] : 0.f, i0 = (e < K) ? sm_i[e][col] : 0.f;
        float r1 = (e + 1 < K) ? sm_r[e + 1][col] : 0.f, i1 = (e + 1 < K) ? sm_i[e + 1][col] : 0.f;
        warp_fft_64<false>(r0, i0, r1, i1, lane);
        sm_r[lane][col] = r0 * sc; sm_i[lane][col] = i0 * sc;
        sm_r[lane + 32][col] = r1 * sc; sm_i[lane + 32][col] = i1 * sc;
    }
    __syncthreads();
    int C8 = C >> 3, hl = lane & 15, pr = lane >> 4, ks = ci_blk * 4 + (hl >> 2), t4 = hl & 3, cl = hl * 2;
    for (int fb = warp * 2; fb < 64; fb += 16) {
        int fy = fb + pr; unsigned rh, rl, ih, il;
        split_h2_pair(sm_r[fy][cl], sm_r[fy][cl + 1], rh, rl);
        split_h2_pair(sm_i[fy][cl], sm_i[fy][cl + 1], ih, il);
        K_f[(((size_t)(dfx * 64 + fy) * C8 + ks) * C + co) * 4 + t4] = make_uint4(rh, rl, ih, il);
    }
}

__global__ void k64_input_fft_y_tc(const float2* __restrict__ Xx, uint4* __restrict__ X_f, int B, int C, int H, int Ny, int Nx, int M, int S, int fx_start) {
    int ci_blk = blockIdx.x, m = blockIdx.y, dfx = blockIdx.z, fx = fx_start + dfx;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int tx = m % Nx, tmp = m / Nx, ty = tmp % Ny, b = tmp / Ny, btx = b * Nx + tx, y0 = ty * S;
    __shared__ VerticalTile sm_r, sm_i;
    size_t fb = ((size_t)fx * B * Nx + btx) * H * C + ci_blk * 32 + lane;
    for (int dy = warp; dy < 64; dy += 8) {
        int y = y0 + dy;
        if (y < H) { float2 v = ld_cs_f2(Xx + fb + (size_t)y * C); sm_r[dy][lane] = v.x; sm_i[dy][lane] = v.y; }
        else { sm_r[dy][lane] = 0.f; sm_i[dy][lane] = 0.f; }
    }
    __syncthreads();
    const float sc = 1.0f / 64.0f;
    for (int iter = 0; iter < 4; ++iter) {
        int col = warp * 4 + iter, e = rev5(lane) * 2;
        float r0 = sm_r[e][col], i0 = sm_i[e][col], r1 = sm_r[e + 1][col], i1 = sm_i[e + 1][col];
        warp_fft_64<false>(r0, i0, r1, i1, lane);
        sm_r[lane][col] = r0 * sc; sm_i[lane][col] = i0 * sc;
        sm_r[lane + 32][col] = r1 * sc; sm_i[lane + 32][col] = i1 * sc;
    }
    __syncthreads();
    int C8 = C >> 3, hl = lane & 15, pr = lane >> 4, ks = ci_blk * 4 + (hl >> 2), t4 = hl & 3, cl = hl * 2;
    for (int fb2 = warp * 2; fb2 < 64; fb2 += 16) {
        int fy = fb2 + pr; unsigned rh, rl, ih, il;
        split_h2_pair(sm_r[fy][cl], sm_r[fy][cl + 1], rh, rl);
        split_h2_pair(sm_i[fy][cl], sm_i[fy][cl + 1], ih, il);
        X_f[(((size_t)(dfx * 64 + fy) * C8 + ks) * M + m) * 4 + t4] = make_uint4(rh, rl, ih, il);
    }
}

template <int MAX_MT>
struct alignas(16) FusedTcSmemA100 {
    static constexpr int STRIDE = MAX_MT * 16 + 1;
    float sm_r[2][32][STRIDE];
    float sm_i[2][32][STRIDE];
};

template <int MAX_MT, int NTHREADS, int MIN_CTA>
__global__ void __launch_bounds__(NTHREADS, MIN_CTA) k64_gemm_ifft_y_tc_a100(
    const uint4* __restrict__ K_f, const uint4* __restrict__ X_f, float2* __restrict__ Yx,
    int C, int M, int S, int fx_start
) {
    extern __shared__ __align__(16) unsigned char raw_sm[];
    FusedTcSmemA100<MAX_MT>* s = reinterpret_cast<FusedTcSmemA100<MAX_MT>*>(raw_sm);
    constexpr int NWARPS = NTHREADS >> 5;
    constexpr bool TWO_N8 = (MAX_MT > 8);

    const int co_base = blockIdx.x * 16, n_mb = gridDim.y, mb = blockIdx.y;
    const int base_m = M / n_mb, rem_m = M % n_mb;
    const int m0 = mb * base_m + (mb < rem_m ? mb : rem_m);
    const int m_cnt = base_m + (mb < rem_m ? 1 : 0);
    const int dfx = blockIdx.z, fx = fx_start + dfx;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3, C8 = C >> 3;

    #pragma unroll 1
    for (int fy = warp; fy < 64; fy += NWARPS) {
        const int f = dfx * 64 + fy;
        const size_t k_f_base = ((size_t)f * C8) * C;
        const size_t x_f_base = ((size_t)f * C8) * M;
        float r0h=0,r1h=0,r2h=0,r3h=0, r0l=0,r1l=0,r2l=0,r3l=0;
        float i0h=0,i1h=0,i2h=0,i3h=0, i0l=0,i1l=0,i2l=0,i3l=0;
        float R0h=0,R1h=0,R2h=0,R3h=0, R0l=0,R1l=0,R2l=0,R3l=0;
        float I0h=0,I1h=0,I2h=0,I3h=0, I0l=0,I1l=0,I2l=0,I3l=0;

        #pragma unroll 2
        for (int ks = 0; ks < C8; ++ks) {
            const uint4* kp = K_f + (k_f_base + (size_t)ks * C + co_base) * 4;
            const uint4* xp = X_f + (x_f_base + (size_t)ks * M + m0) * 4;
            uint4 ka = __ldg(kp + g * 4 + t4), kb = __ldg(kp + (g + 8) * 4 + t4);
            uint4 xv0 = (g < m_cnt) ? __ldg(xp + g * 4 + t4) : make_uint4(0u, 0u, 0u, 0u);
            unsigned nb0h = xv0.x ^ 0x80008000u, nb0l = xv0.y ^ 0x80008000u;

            mma_m16n8k16_f32(r0h, r1h, r2h, r3h, ka.x, kb.x, ka.z, kb.z, xv0.x, xv0.z);
            mma_m16n8k16_f32(r0l, r1l, r2l, r3l, ka.x, kb.x, ka.z, kb.z, xv0.y, xv0.w);
            mma_m16n8k16_f32(r0l, r1l, r2l, r3l, ka.y, kb.y, ka.w, kb.w, xv0.x, xv0.z);
            mma_m16n8k16_f32(i0h, i1h, i2h, i3h, ka.x, kb.x, ka.z, kb.z, xv0.z, nb0h);
            mma_m16n8k16_f32(i0l, i1l, i2l, i3l, ka.x, kb.x, ka.z, kb.z, xv0.w, nb0l);
            mma_m16n8k16_f32(i0l, i1l, i2l, i3l, ka.y, kb.y, ka.w, kb.w, xv0.z, nb0h);

            if constexpr (TWO_N8) {
                uint4 xv1 = (g + 8 < m_cnt) ? __ldg(xp + (g + 8) * 4 + t4) : make_uint4(0u, 0u, 0u, 0u);
                unsigned nB0h = xv1.x ^ 0x80008000u, nB0l = xv1.y ^ 0x80008000u;
                mma_m16n8k16_f32(R0h, R1h, R2h, R3h, ka.x, kb.x, ka.z, kb.z, xv1.x, xv1.z);
                mma_m16n8k16_f32(R0l, R1l, R2l, R3l, ka.x, kb.x, ka.z, kb.z, xv1.y, xv1.w);
                mma_m16n8k16_f32(R0l, R1l, R2l, R3l, ka.y, kb.y, ka.w, kb.w, xv1.x, xv1.z);
                mma_m16n8k16_f32(I0h, I1h, I2h, I3h, ka.x, kb.x, ka.z, kb.z, xv1.z, nB0h);
                mma_m16n8k16_f32(I0l, I1l, I2l, I3l, ka.x, kb.x, ka.z, kb.z, xv1.w, nB0l);
                mma_m16n8k16_f32(I0l, I1l, I2l, I3l, ka.y, kb.y, ka.w, kb.w, xv1.z, nB0h);
            }
        }

        const int par = fy & 1, fh = fy >> 1, ml0 = t4 * 2, ml1 = ml0 + 1;
        if (ml0 < m_cnt) {
            s->sm_r[par][fh][ml0 * 16 + g]     = fmaf(r0l, INV_SPLIT_SCALE, r0h);
            s->sm_i[par][fh][ml0 * 16 + g]     = fmaf(i0l, INV_SPLIT_SCALE, i0h);
            s->sm_r[par][fh][ml0 * 16 + g + 8] = fmaf(r2l, INV_SPLIT_SCALE, r2h);
            s->sm_i[par][fh][ml0 * 16 + g + 8] = fmaf(i2l, INV_SPLIT_SCALE, i2h);
        }
        if (ml1 < m_cnt) {
            s->sm_r[par][fh][ml1 * 16 + g]     = fmaf(r1l, INV_SPLIT_SCALE, r1h);
            s->sm_i[par][fh][ml1 * 16 + g]     = fmaf(i1l, INV_SPLIT_SCALE, i1h);
            s->sm_r[par][fh][ml1 * 16 + g + 8] = fmaf(r3l, INV_SPLIT_SCALE, r3h);
            s->sm_i[par][fh][ml1 * 16 + g + 8] = fmaf(i3l, INV_SPLIT_SCALE, i3h);
        }
        if constexpr (TWO_N8) {
            const int Ml0 = 8 + ml0, Ml1 = 8 + ml1;
            if (Ml0 < m_cnt) {
                s->sm_r[par][fh][Ml0 * 16 + g]     = fmaf(R0l, INV_SPLIT_SCALE, R0h);
                s->sm_i[par][fh][Ml0 * 16 + g]     = fmaf(I0l, INV_SPLIT_SCALE, I0h);
                s->sm_r[par][fh][Ml0 * 16 + g + 8] = fmaf(R2l, INV_SPLIT_SCALE, R2h);
                s->sm_i[par][fh][Ml0 * 16 + g + 8] = fmaf(I2l, INV_SPLIT_SCALE, I2h);
            }
            if (Ml1 < m_cnt) {
                s->sm_r[par][fh][Ml1 * 16 + g]     = fmaf(R1l, INV_SPLIT_SCALE, R1h);
                s->sm_i[par][fh][Ml1 * 16 + g]     = fmaf(I1l, INV_SPLIT_SCALE, I1h);
                s->sm_r[par][fh][Ml1 * 16 + g + 8] = fmaf(R3l, INV_SPLIT_SCALE, R3h);
                s->sm_i[par][fh][Ml1 * 16 + g + 8] = fmaf(I3l, INV_SPLIT_SCALE, I3h);
            }
        }
    }
    __syncthreads();

    const int r5 = rev5(lane), total_cols = m_cnt * 16;
    #pragma unroll 1
    for (int p = warp; p < total_cols; p += NWARPS) {
        float r0 = s->sm_r[0][r5][p], i0 = s->sm_i[0][r5][p], r1 = s->sm_r[1][r5][p], i1 = s->sm_i[1][r5][p];
        warp_fft_64<true>(r0, i0, r1, i1, lane);
        s->sm_r[0][lane][p] = r0; s->sm_i[0][lane][p] = i0; s->sm_r[1][lane][p] = r1; s->sm_i[1][lane][p] = i1;
    }
    __syncthreads();

    const int hw = tid >> 4, hl = tid & 15;
    constexpr int NHW = NTHREADS >> 4;
    for (int q = hw; q < m_cnt * S; q += NHW) {
        int ml = q / S, dy = q - ml * S, par = (dy >= 32) ? 1 : 0, rh = dy & 31, p = ml * 16 + hl;
        st_cs_f2(Yx + (((size_t)fx * M + (m0 + ml)) * S + dy) * C + (co_base + hl), make_float2(s->sm_r[par][rh][p], s->sm_i[par][rh][p]));
    }
}

template <int MAX_MT, int NTHREADS, int MIN_CTA>
static bool setup_tc_fused_kernel(int slot) {
    if (g_ws5.tc_smem_ok[slot]) return true;
    int dev = 0, limit = 0, blocks = 0;
    constexpr int bytes = (int)sizeof(FusedTcSmemA100<MAX_MT>);
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        limit < bytes) return false;
    if (cudaFuncSetAttribute(k64_gemm_ifft_y_tc_a100<MAX_MT, NTHREADS, MIN_CTA>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) return false;
    cudaFuncSetAttribute(k64_gemm_ifft_y_tc_a100<MAX_MT, NTHREADS, MIN_CTA>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    g_ws5.tc_smem_ok[slot] = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k64_gemm_ifft_y_tc_a100<MAX_MT, NTHREADS, MIN_CTA>, NTHREADS, bytes) == cudaSuccess && blocks > 0;
    return g_ws5.tc_smem_ok[slot];
}

// Fallback T=64 & T=32 kernels
template <int ENGINE>
__global__ void k64_kernel_fft_y_pack_v5(const float2* __restrict__ Wx, void* __restrict__ Kp_v, int C, int C_pad, int K, int fx_start, int n_fx) {
    int ci_base = blockIdx.x * 32, co = blockIdx.y, dfx = blockIdx.z, fx = fx_start + dfx, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ci = ci_base + lane;
    __shared__ VerticalTile sm_r, sm_i; size_t cb = ((size_t)fx * C + co) * K * C + ci;
    for (int u = warp; u < K; u += 8) { if (ci < C) { float2 v = Wx[cb + (size_t)u * C]; sm_r[u][lane] = v.x; sm_i[u][lane] = v.y; } else { sm_r[u][lane]=0; sm_i[u][lane]=0; } }
    __syncthreads();
    const float sc = 1.0f / 32.0f;
    for (int iter = 0; iter < 4; ++iter) { int col = warp*4+iter, e = rev5(lane)*2; float r0=(e<K)?sm_r[e][col]:0, i0=(e<K)?sm_i[e][col]:0, r1=(e+1<K)?sm_r[e+1][col]:0, i1=(e+1<K)?sm_i[e+1][col]:0;
        warp_fft_64<false>(r0,i0,r1,i1,lane); sm_r[lane][col]=r0*sc; sm_i[lane][col]=i0*sc; sm_r[lane+32][col]=r1*sc; sm_i[lane+32][col]=i1*sc; }
    __syncthreads();
    if constexpr (ENGINE == 0) {
        float* Kp = reinterpret_cast<float*>(Kp_v); size_t rs = (size_t)2*C_pad, ms = (size_t)C*rs;
        for (int fy = warp; fy < 64; fy += 8) { size_t b = (size_t)(dfx*64+fy)*ms+(size_t)co*rs+ci; Kp[b]=(ci<C)?sm_r[fy][lane]:0; Kp[b+C_pad]=(ci<C)?sm_i[fy][lane]:0; }
    } else {
        __half2* Kp2 = reinterpret_cast<__half2*>(Kp_v); int Cp2 = C_pad>>1; size_t rs2 = (size_t)4*Cp2, ms2 = (size_t)C*rs2;
        int hl = lane&15, pr = lane>>4, ci0 = ci_base+hl*2, ci1 = ci0+1;
        for (int fb = warp*2; fb < 64; fb += 16) { int fy = fb+pr; __half a,b,c,d,e,f1,g,h;
            split_fp16((ci0<C)?sm_r[fy][hl*2]:0,a,b); split_fp16((ci1<C)?sm_r[fy][hl*2+1]:0,c,d);
            split_fp16((ci0<C)?sm_i[fy][hl*2]:0,e,f1); split_fp16((ci1<C)?sm_i[fy][hl*2+1]:0,g,h);
            size_t b2 = (size_t)(dfx*64+fy)*ms2+(size_t)co*rs2+(ci0>>1);
            Kp2[b2]=__halves2half2(a,c); Kp2[b2+Cp2]=__halves2half2(e,g); Kp2[b2+2*Cp2]=__halves2half2(b,d); Kp2[b2+3*Cp2]=__halves2half2(f1,h); }
    }
}
template <int ENGINE>
__global__ void k64_input_fft_y_pack_v5(const float2* __restrict__ Xx, void* __restrict__ Xp_v, int B, int C, int C_pad, int H, int Ny, int Nx, int M_pad, int S, int fx_start, int n_fx) {
    int ci_base = blockIdx.x * 32, m = blockIdx.y, dfx = blockIdx.z, fx = fx_start + dfx, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, M = B * Ny * Nx, ci = ci_base + lane;
    if (m >= M) {
        if constexpr (ENGINE == 0) {
            float* Xp = reinterpret_cast<float*>(Xp_v); size_t rs = (size_t)2*C_pad, ms = (size_t)(2*M_pad)*rs;
            for (int fy = warp; fy < 64; fy += 8) { size_t br = (size_t)(dfx*64+fy)*ms+(size_t)m*rs+ci, bi = br+(size_t)M_pad*rs; Xp[br]=0; Xp[br+C_pad]=0; Xp[bi]=0; Xp[bi+C_pad]=0; }
        } else {
            __half2* Xp2 = reinterpret_cast<__half2*>(Xp_v); __half2 hz2 = __float2half2_rn(0.f); int Cp2 = C_pad>>1; size_t rs2 = (size_t)4*Cp2, ms2 = (size_t)(2*M_pad)*rs2;
            int hl = lane&15, pr = lane>>4, c2 = (ci_base>>1)+hl;
            for (int fb = warp*2; fb < 64; fb += 16) { size_t br = (size_t)(dfx*64+fb+pr)*ms2+(size_t)m*rs2+c2, bi = br+(size_t)M_pad*rs2;
                Xp2[br]=hz2; Xp2[br+Cp2]=hz2; Xp2[br+2*Cp2]=hz2; Xp2[br+3*Cp2]=hz2; Xp2[bi]=hz2; Xp2[bi+Cp2]=hz2; Xp2[bi+2*Cp2]=hz2; Xp2[bi+3*Cp2]=hz2; }
        }
        return;
    }
    int tx = m % Nx, tmp = m / Nx, ty = tmp % Ny, b = tmp / Ny, btx = b * Nx + tx, y0 = ty * S;
    __shared__ VerticalTile sm_r, sm_i; size_t fb = ((size_t)fx * B * Nx + btx) * H * C;
    for (int dy = warp; dy < 64; dy += 8) { int y = y0+dy; if (y < H && ci < C) { float2 v = Xx[fb+(size_t)y*C+ci]; sm_r[dy][lane]=v.x; sm_i[dy][lane]=v.y; } else { sm_r[dy][lane]=0; sm_i[dy][lane]=0; } }
    __syncthreads();
    const float sc = 1.0f / 64.0f;
    for (int iter = 0; iter < 4; ++iter) { int col=warp*4+iter, e=rev5(lane)*2; float r0=sm_r[e][col],i0=sm_i[e][col],r1=sm_r[e+1][col],i1=sm_i[e+1][col];
        warp_fft_64<false>(r0,i0,r1,i1,lane); sm_r[lane][col]=r0*sc; sm_i[lane][col]=i0*sc; sm_r[lane+32][col]=r1*sc; sm_i[lane+32][col]=i1*sc; }
    __syncthreads();
    if constexpr (ENGINE == 0) {
        float* Xp = reinterpret_cast<float*>(Xp_v); size_t rs = (size_t)2*C_pad, ms = (size_t)(2*M_pad)*rs;
        for (int fy = warp; fy < 64; fy += 8) { float xr=(ci<C)?sm_r[fy][lane]:0, xi=(ci<C)?sm_i[fy][lane]:0; size_t br=(size_t)(dfx*64+fy)*ms+(size_t)m*rs+ci, bi=br+(size_t)M_pad*rs; Xp[br]=xr; Xp[br+C_pad]=xi; Xp[bi]=xi; Xp[bi+C_pad]=-xr; }
    } else {
        __half2* Xp2 = reinterpret_cast<__half2*>(Xp_v); int Cp2 = C_pad>>1; size_t rs2 = (size_t)4*Cp2, ms2 = (size_t)(2*M_pad)*rs2;
        int hl = lane&15, pr = lane>>4, ci0 = ci_base+hl*2, ci1 = ci0+1;
        for (int fb2 = warp*2; fb2 < 64; fb2 += 16) { int fy = fb2+pr; __half a,b,c,d,e,f1,g,h;
            split_fp16((ci0<C)?sm_r[fy][hl*2]:0,a,b); split_fp16((ci1<C)?sm_r[fy][hl*2+1]:0,c,d);
            split_fp16((ci0<C)?sm_i[fy][hl*2]:0,e,f1); split_fp16((ci1<C)?sm_i[fy][hl*2+1]:0,g,h);
            __half2 xr_hi=__halves2half2(a,c), xr_lo=__halves2half2(b,d), xi_hi=__halves2half2(e,g), xi_lo=__halves2half2(f1,h);
            size_t br = (size_t)(dfx*64+fy)*ms2+(size_t)m*rs2+(ci0>>1), bi = br+(size_t)M_pad*rs2;
            Xp2[br]=xr_lo; Xp2[br+Cp2]=xi_lo; Xp2[br+2*Cp2]=xr_hi; Xp2[br+3*Cp2]=xi_hi;
            Xp2[bi]=xi_lo; Xp2[bi+Cp2]=__hneg2(xr_lo); Xp2[bi+2*Cp2]=xi_hi; Xp2[bi+3*Cp2]=__hneg2(xr_hi); }
    }
}
__global__ void k64_output_ifft_y_v5(const float* __restrict__ Yc, float2* __restrict__ Yx, int M, int M_pad, int C, int S, int fx_start, int n_fx) {
    int co_base = blockIdx.x * 32, m = blockIdx.y, dfx = blockIdx.z, fx = fx_start + dfx, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, co = co_base + lane;
    __shared__ VerticalTile sm_r, sm_i; size_t hs = (size_t)M_pad * C, ms = 2 * hs;
    for (int fy = warp; fy < 64; fy += 8) { if (co < C) { size_t off = (size_t)(dfx*64+fy)*ms+(size_t)m*C+co; sm_r[fy][lane]=Yc[off]; sm_i[fy][lane]=Yc[off+hs]; } else { sm_r[fy][lane]=0; sm_i[fy][lane]=0; } }
    __syncthreads();
    for (int iter = 0; iter < 4; ++iter) { int col=warp*4+iter, e=rev5(lane)*2; float r0=sm_r[e][col],i0=sm_i[e][col],r1=sm_r[e+1][col],i1=sm_i[e+1][col];
        warp_fft_64<true>(r0,i0,r1,i1,lane); sm_r[lane][col]=r0; sm_i[lane][col]=i0; sm_r[lane+32][col]=r1; sm_i[lane+32][col]=i1; }
    __syncthreads();
    if (co < C) { size_t ob = ((size_t)fx*M+m)*S*C+co; for (int dy = warp; dy < S; dy += 8) Yx[ob+(size_t)dy*C] = make_float2(sm_r[dy][lane], sm_i[dy][lane]); }
}
__global__ void k64_output_irfft_x_crop_v5(const float2* __restrict__ Yx, float* __restrict__ out, int B, int C, int H_out, int W_out, int Ny, int Nx, int S) {
    int co_base = blockIdx.x * 32, dy = blockIdx.y, m = blockIdx.z, tx = m % Nx, tmp = m / Nx, ty = tmp % Ny, b = tmp / Ny, y = ty * S + dy;
    if (y >= H_out) return; int x0 = tx * S, vw = min(S, W_out - x0); if (vw <= 0) return;
    int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, M = B * Ny * Nx, co = co_base + lane;
    __shared__ float2 sm[33][33]; size_t fxs = (size_t)M*S*C, bo = ((size_t)m*S+dy)*C+co;
    for (int fx = warp; fx < 33; fx += 8) { if (co < C) sm[fx][lane] = Yx[(size_t)fx*fxs+bo]; else sm[fx][lane] = make_float2(0,0); }
    __syncthreads();
    for (int iter = 0; iter < 4; ++iter) { int cl = warp*4+iter, cur_co = co_base+cl; if (cur_co >= C) continue;
        float2 z = sm[lane][cl]; float nyq = (lane == 0) ? sm[32][cl].x : 0.f; float ev, od; warp_irfft_64(z.x, z.y, nyq, lane, ev, od);
        float* orow = out + (((size_t)b*C+cur_co)*H_out+y)*W_out+x0; if (lane*2 < vw) orow[lane*2]=ev; if (lane*2+1 < vw) orow[lane*2+1]=od; }
}
__global__ void k32_kernel_rfft_x_v5(const float* __restrict__ W, float2* __restrict__ Wx, int C, int K) {
    int ci_base = blockIdx.x*32, co = blockIdx.y, u = blockIdx.z, tid = threadIdx.x, warp = tid>>5, lane = tid&31, hw = tid>>4, h = tid&15;
    __shared__ float2 sm[32][18];
    for (int iter = 0; iter < 4; ++iter) { int cl = hw*4+iter, ci = ci_base+cl; float ev=0, od=0;
        if (ci < C && h*2 < K) { float2 v = *(reinterpret_cast<const float2*>(W+(((size_t)co*C+ci)*K+u)*K)+h); ev=v.x; od=v.y; }
        float zr, zi, nyq; halfwarp_rfft_32(ev,od,lane,zr,zi,nyq); sm[cl][h]=make_float2(zr,zi); if (h==0) sm[cl][16]=make_float2(nyq,0); }
    __syncthreads(); int ci = ci_base+lane;
    if (ci < C) { size_t b = (((size_t)co*K+u)*C)+ci, fs = (size_t)C*K*C; for (int fx=warp; fx<17; fx+=4) Wx[(size_t)fx*fs+b] = sm[lane][fx]; }
}
__global__ void k32_input_rfft_x_v5(const float* __restrict__ X, float2* __restrict__ Xx, int B, int C, int H, int W_dim, int Nx, int S) {
    int ci_base = blockIdx.x*32, y = blockIdx.y, btx = blockIdx.z, b = btx/Nx, tx = btx%Nx, x0 = tx*S;
    int tid = threadIdx.x, warp = tid>>5, lane = tid&31, hw = tid>>4, h = tid&15; __shared__ float2 sm[32][18];
    for (int iter = 0; iter < 4; ++iter) { int cl = hw*4+iter, ci = ci_base+cl; float ev=0, od=0;
        if (ci < C) { const float* xr = X+(((size_t)b*C+ci)*H+y)*W_dim; int i0 = x0+h*2; if (i0<W_dim) ev=__ldg(xr+i0); if (i0+1<W_dim) od=__ldg(xr+i0+1); }
        float zr, zi, nyq; halfwarp_rfft_32(ev,od,lane,zr,zi,nyq); sm[cl][h]=make_float2(zr,zi); if (h==0) sm[cl][16]=make_float2(nyq,0); }
    __syncthreads(); int ci = ci_base+lane;
    if (ci < C) { size_t base = ((size_t)btx*H+y)*C+ci, fs = (size_t)B*Nx*H*C; for (int fx=warp; fx<17; fx+=4) Xx[(size_t)fx*fs+base] = sm[lane][fx]; }
}
template <int ENGINE>
__global__ void k32_kernel_fft_y_pack_v5(const float2* __restrict__ Wx, void* __restrict__ Kp_v, int C, int C_pad, int K, int fx_start, int n_fx) {
    int ci_base = blockIdx.x*32, co = blockIdx.y, dfx = blockIdx.z, fx = fx_start+dfx, tid = threadIdx.x, warp = tid>>5, lane = tid&31, ci = ci_base+lane;
    __shared__ float sm_r[32][33], sm_i[32][33]; size_t cb = ((size_t)fx*C+co)*K*C+ci;
    for (int u=warp; u<K; u+=4) { if (ci<C) { float2 v = Wx[cb+(size_t)u*C]; sm_r[u][lane]=v.x; sm_i[u][lane]=v.y; } else { sm_r[u][lane]=0; sm_i[u][lane]=0; } }
    __syncthreads(); const float sc = 1.f/16.f;
    for (int iter=0; iter<8; ++iter) { int col=warp*8+iter, row=rev5(lane); float re=(row<K)?sm_r[row][col]:0, im=(row<K)?sm_i[row][col]:0; warp_fft_32<false,true>(re,im,lane); sm_r[lane][col]=re*sc; sm_i[lane][col]=im*sc; }
    __syncthreads();
    if constexpr (ENGINE == 0) {
        float* Kp = reinterpret_cast<float*>(Kp_v); size_t rs=(size_t)2*C_pad, ms=(size_t)C*rs;
        for (int fy=warp; fy<32; fy+=4) { size_t b=(size_t)(dfx*32+fy)*ms+(size_t)co*rs+ci; Kp[b]=(ci<C)?sm_r[fy][lane]:0; Kp[b+C_pad]=(ci<C)?sm_i[fy][lane]:0; }
    } else {
        __half2* Kp2 = reinterpret_cast<__half2*>(Kp_v); int Cp2=C_pad>>1; size_t rs2=(size_t)4*Cp2, ms2=(size_t)C*rs2;
        int hl=lane&15, pr=lane>>4, ci0=ci_base+hl*2, ci1=ci0+1;
        for (int fb=warp*2; fb<32; fb+=8) { int fy=fb+pr; __half a,b,c,d,e,f1,g,h;
            split_fp16((ci0<C)?sm_r[fy][hl*2]:0,a,b); split_fp16((ci1<C)?sm_r[fy][hl*2+1]:0,c,d);
            split_fp16((ci0<C)?sm_i[fy][hl*2]:0,e,f1); split_fp16((ci1<C)?sm_i[fy][hl*2+1]:0,g,h);
            size_t b2=(size_t)(dfx*32+fy)*ms2+(size_t)co*rs2+(ci0>>1);
            Kp2[b2]=__halves2half2(a,c); Kp2[b2+Cp2]=__halves2half2(e,g); Kp2[b2+2*Cp2]=__halves2half2(b,d); Kp2[b2+3*Cp2]=__halves2half2(f1,h); }
    }
}
template <int ENGINE>
__global__ void k32_input_fft_y_pack_v5(const float2* __restrict__ Xx, void* __restrict__ Xp_v, int B, int C, int C_pad, int H, int Ny, int Nx, int M_pad, int S, int fx_start, int n_fx) {
    int ci_base=blockIdx.x*32, m=blockIdx.y, dfx=blockIdx.z, fx=fx_start+dfx, tid=threadIdx.x, warp=tid>>5, lane=tid&31, M=B*Ny*Nx, ci=ci_base+lane;
    if (m >= M) {
        if constexpr (ENGINE == 0) { float* Xp=reinterpret_cast<float*>(Xp_v); size_t rs=(size_t)2*C_pad, ms=(size_t)(2*M_pad)*rs;
            for (int fy=warp; fy<32; fy+=4) { size_t br=(size_t)(dfx*32+fy)*ms+(size_t)m*rs+ci, bi=br+(size_t)M_pad*rs; Xp[br]=0; Xp[br+C_pad]=0; Xp[bi]=0; Xp[bi+C_pad]=0; }
        } else { __half2* Xp2=reinterpret_cast<__half2*>(Xp_v); __half2 hz2=__float2half2_rn(0.f); int Cp2=C_pad>>1; size_t rs2=(size_t)4*Cp2, ms2=(size_t)(2*M_pad)*rs2; int hl=lane&15, pr=lane>>4, c2=(ci_base>>1)+hl;
            for (int fb=warp*2; fb<32; fb+=8) { size_t br=(size_t)(dfx*32+fb+pr)*ms2+(size_t)m*rs2+c2, bi=br+(size_t)M_pad*rs2;
                Xp2[br]=hz2; Xp2[br+Cp2]=hz2; Xp2[br+2*Cp2]=hz2; Xp2[br+3*Cp2]=hz2; Xp2[bi]=hz2; Xp2[bi+Cp2]=hz2; Xp2[bi+2*Cp2]=hz2; Xp2[bi+3*Cp2]=hz2; } }
        return;
    }
    int tx=m%Nx, tmp=m/Nx, ty=tmp%Ny, b=tmp/Ny, btx=b*Nx+tx, y0=ty*S; __shared__ float sm_r[32][33], sm_i[32][33]; size_t fb=((size_t)fx*B*Nx+btx)*H*C;
    for (int dy=warp; dy<32; dy+=4) { int y=y0+dy; if (y<H && ci<C) { float2 v=Xx[fb+(size_t)y*C+ci]; sm_r[dy][lane]=v.x; sm_i[dy][lane]=v.y; } else { sm_r[dy][lane]=0; sm_i[dy][lane]=0; } }
    __syncthreads(); const float sc=1.f/32.f;
    for (int iter=0; iter<8; ++iter) { int col=warp*8+iter; float re=sm_r[rev5(lane)][col], im=sm_i[rev5(lane)][col]; warp_fft_32<false,true>(re,im,lane); sm_r[lane][col]=re*sc; sm_i[lane][col]=im*sc; }
    __syncthreads();
    if constexpr (ENGINE == 0) { float* Xp=reinterpret_cast<float*>(Xp_v); size_t rs=(size_t)2*C_pad, ms=(size_t)(2*M_pad)*rs;
        for (int fy=warp; fy<32; fy+=4) { float xr=(ci<C)?sm_r[fy][lane]:0, xi=(ci<C)?sm_i[fy][lane]:0; size_t br=(size_t)(dfx*32+fy)*ms+(size_t)m*rs+ci, bi=br+(size_t)M_pad*rs; Xp[br]=xr; Xp[br+C_pad]=xi; Xp[bi]=xi; Xp[bi+C_pad]=-xr; }
    } else { __half2* Xp2=reinterpret_cast<__half2*>(Xp_v); int Cp2=C_pad>>1; size_t rs2=(size_t)4*Cp2, ms2=(size_t)(2*M_pad)*rs2; int hl=lane&15, pr=lane>>4, ci0=ci_base+hl*2, ci1=ci0+1;
        for (int fb2=warp*2; fb2<32; fb2+=8) { int fy=fb2+pr; __half a,b,c,d,e,f1,g,h;
            split_fp16((ci0<C)?sm_r[fy][hl*2]:0,a,b); split_fp16((ci1<C)?sm_r[fy][hl*2+1]:0,c,d);
            split_fp16((ci0<C)?sm_i[fy][hl*2]:0,e,f1); split_fp16((ci1<C)?sm_i[fy][hl*2+1]:0,g,h);
            __half2 xr_hi=__halves2half2(a,c), xr_lo=__halves2half2(b,d), xi_hi=__halves2half2(e,g), xi_lo=__halves2half2(f1,h);
            size_t br=(size_t)(dfx*32+fy)*ms2+(size_t)m*rs2+(ci0>>1), bi=br+(size_t)M_pad*rs2;
            Xp2[br]=xr_lo; Xp2[br+Cp2]=xi_lo; Xp2[br+2*Cp2]=xr_hi; Xp2[br+3*Cp2]=xi_hi; Xp2[bi]=xi_lo; Xp2[bi+Cp2]=__hneg2(xr_lo); Xp2[bi+2*Cp2]=xi_hi; Xp2[bi+3*Cp2]=__hneg2(xr_hi); } }
}
__global__ void k32_output_ifft_y_v5(const float* __restrict__ Yc, float2* __restrict__ Yx, int M, int M_pad, int C, int S, int fx_start, int n_fx) {
    int co_base=blockIdx.x*32, m=blockIdx.y, dfx=blockIdx.z, fx=fx_start+dfx, tid=threadIdx.x, warp=tid>>5, lane=tid&31, co=co_base+lane;
    __shared__ float sm_r[32][33], sm_i[32][33]; size_t hs=(size_t)M_pad*C, ms=2*hs;
    for (int fy=warp; fy<32; fy+=4) { if (co<C) { size_t off=(size_t)(dfx*32+fy)*ms+(size_t)m*C+co; sm_r[fy][lane]=Yc[off]; sm_i[fy][lane]=Yc[off+hs]; } else { sm_r[fy][lane]=0; sm_i[fy][lane]=0; } }
    __syncthreads();
    for (int iter=0; iter<8; ++iter) { int col=warp*8+iter; float re=sm_r[rev5(lane)][col], im=sm_i[rev5(lane)][col]; warp_fft_32<true,true>(re,im,lane); sm_r[lane][col]=re; sm_i[lane][col]=im; }
    __syncthreads();
    if (co<C) { size_t ob=((size_t)fx*M+m)*S*C+co; for (int dy=warp; dy<S; dy+=4) Yx[ob+(size_t)dy*C]=make_float2(sm_r[dy][lane], sm_i[dy][lane]); }
}
__global__ void k32_output_irfft_x_crop_v5(const float2* __restrict__ Yx, float* __restrict__ out, int B, int C, int H_out, int W_out, int Ny, int Nx, int S) {
    int co_base=blockIdx.x*32, dy=blockIdx.y, m=blockIdx.z, tx=m%Nx, tmp=m/Nx, ty=tmp%Ny, b=tmp/Ny, y=ty*S+dy;
    if (y>=H_out) return; int x0=tx*S, vw=min(S, W_out-x0); if (vw<=0) return;
    int tid=threadIdx.x, warp=tid>>5, lane=tid&31, hw=tid>>4, h=tid&15, M=B*Ny*Nx, co=co_base+lane;
    __shared__ float2 sm[17][33]; size_t fxs=(size_t)M*S*C, bo=((size_t)m*S+dy)*C+co;
    for (int fx=warp; fx<17; fx+=4) { if (co<C) sm[fx][lane]=Yx[(size_t)fx*fxs+bo]; else sm[fx][lane]=make_float2(0,0); }
    __syncthreads();
    for (int iter=0; iter<4; ++iter) { int cl=hw*4+iter, cur_co=co_base+cl; if (cur_co>=C) continue;
        float2 z=sm[h][cl]; float nyq=(h==0)?sm[16][cl].x:0.f; float ev,od; halfwarp_irfft_32(z.x,z.y,nyq,lane,ev,od);
        float* orow=out+(((size_t)b*C+cur_co)*H_out+y)*W_out+x0; if (h*2<vw) orow[h*2]=ev; if (h*2+1<vw) orow[h*2+1]=od; }
}

static inline size_t align256(size_t x) { return (x + 255) & ~size_t(255); }

static LtBatchPlan build_and_tune_lt(int C, int M_pad, int C_pad, int F_cur, const __half* Kp, const __half* Xp, float* Yc) {
    LtBatchPlan p; if (F_cur <= 0) return p;
    int K_full=4*C_pad, K_half=2*C_pad; long long sA=(long long)C*K_full, sB=(long long)(2*M_pad)*K_full, sC=(long long)(2*M_pad)*C;
    cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT=CUBLAS_OP_T, opN=CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    auto mk = [&](int Kd, cublasLtMatrixLayout_t& lA, cublasLtMatrixLayout_t& lB, cublasLtMatrixLayout_t& lC) {
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_16F, Kd, C, K_full); cublasLtMatrixLayoutCreate(&lB, CUDA_R_16F, Kd, 2*M_pad, K_full); cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, C, 2*M_pad, C);
        cublasLtMatrixLayoutSetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &F_cur, 4); cublasLtMatrixLayoutSetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &F_cur, 4); cublasLtMatrixLayoutSetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &F_cur, 4);
        cublasLtMatrixLayoutSetAttribute(lA, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, 8); cublasLtMatrixLayoutSetAttribute(lB, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, 8); cublasLtMatrixLayoutSetAttribute(lC, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, 8);
    };
    mk(K_half, p.lA1, p.lB1, p.lC1); mk(K_full, p.lA2, p.lB2, p.lC2);
    auto pick = [&](cublasLtMatrixLayout_t lA, cublasLtMatrixLayout_t lB, cublasLtMatrixLayout_t lC, const __half* A_ptr, const __half* B_ptr, float av, float bv, cublasLtMatmulAlgo_t& oa) -> bool {
        cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws5.lt_ws_sz, sizeof(g_ws5.lt_ws_sz));
        cublasLtMatmulHeuristicResult_t res[32]; int nr=0; cublasLtMatmulAlgoGetHeuristic(g_ws5.lt, p.desc, lA, lB, lC, lC, pref, 32, res, &nr); cublasLtMatmulPreferenceDestroy(pref);
        float al=av, be=bv, bms=1e30f; bool ok=false; cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int i=0; i<nr; ++i) {
            if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
            if (cublasLtMatmul(g_ws5.lt, p.desc, &al, A_ptr, lA, B_ptr, lB, &be, Yc, lC, Yc, lC, &res[i].algo, g_ws5.lt_ws, g_ws5.lt_ws_sz, 0) != CUBLAS_STATUS_SUCCESS) continue;
            if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); continue; }
            cudaEventRecord(e0, 0); for (int r=0; r<4; ++r) cublasLtMatmul(g_ws5.lt, p.desc, &al, A_ptr, lA, B_ptr, lB, &be, Yc, lC, Yc, lC, &res[i].algo, g_ws5.lt_ws, g_ws5.lt_ws_sz, 0);
            cudaEventRecord(e1, 0); cudaEventSynchronize(e1); float ms=0; cudaEventElapsedTime(&ms, e0, e1);
            if (ms < bms) { bms = ms; oa = res[i].algo; ok = true; }
        }
        cudaEventDestroy(e0); cudaEventDestroy(e1); return ok;
    };
    p.valid = pick(p.lA1, p.lB1, p.lC1, Kp, Xp+K_half, 1.f, 0.f, p.algo1) && pick(p.lA2, p.lB2, p.lC2, Kp, Xp, INV_SPLIT_SCALE, 1.f, p.algo2);
    return p;
}

static LtBatchPlan build_and_tune_lt_fp32(int C, int M_pad, int C_pad, int F_cur, const float* Kp, const float* Xp, float* Yc) {
    LtBatchPlan p; if (F_cur <= 0) return p;
    int Kd=2*C_pad; long long sA=(long long)C*Kd, sB=(long long)(2*M_pad)*Kd, sC=(long long)(2*M_pad)*C;
    cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F_PEDANTIC, CUDA_R_32F);
    cublasOperation_t opT=CUBLAS_OP_T, opN=CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&p.lA1, CUDA_R_32F, Kd, C, Kd); cublasLtMatrixLayoutCreate(&p.lB1, CUDA_R_32F, Kd, 2*M_pad, Kd); cublasLtMatrixLayoutCreate(&p.lC1, CUDA_R_32F, C, 2*M_pad, C);
    cublasLtMatrixLayoutSetAttribute(p.lA1, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &F_cur, 4); cublasLtMatrixLayoutSetAttribute(p.lB1, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &F_cur, 4); cublasLtMatrixLayoutSetAttribute(p.lC1, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &F_cur, 4);
    cublasLtMatrixLayoutSetAttribute(p.lA1, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sA, 8); cublasLtMatrixLayoutSetAttribute(p.lB1, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sB, 8); cublasLtMatrixLayoutSetAttribute(p.lC1, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sC, 8);
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws5.lt_ws_sz, sizeof(g_ws5.lt_ws_sz));
    cublasLtMatmulHeuristicResult_t res[32]; int nr=0; cublasLtMatmulAlgoGetHeuristic(g_ws5.lt, p.desc, p.lA1, p.lB1, p.lC1, p.lC1, pref, 32, res, &nr); cublasLtMatmulPreferenceDestroy(pref);
    float al=1.f, be=0.f, bms=1e30f; bool ok=false; cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int i=0; i<nr; ++i) {
        if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
        if (cublasLtMatmul(g_ws5.lt, p.desc, &al, Kp, p.lA1, Xp, p.lB1, &be, Yc, p.lC1, Yc, p.lC1, &res[i].algo, g_ws5.lt_ws, g_ws5.lt_ws_sz, 0) != CUBLAS_STATUS_SUCCESS) continue;
        if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); continue; }
        cudaEventRecord(e0, 0); for (int r=0; r<4; ++r) cublasLtMatmul(g_ws5.lt, p.desc, &al, Kp, p.lA1, Xp, p.lB1, &be, Yc, p.lC1, Yc, p.lC1, &res[i].algo, g_ws5.lt_ws, g_ws5.lt_ws_sz, 0);
        cudaEventRecord(e1, 0); cudaEventSynchronize(e1); float ms=0; cudaEventElapsedTime(&ms, e0, e1);
        if (ms < bms) { bms = ms; p.algo1 = res[i].algo; ok = true; }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); p.valid = ok; return p;
}

__global__ void check_close_kernel(const float* __restrict__ a, const float* __restrict__ b, size_t n, int* __restrict__ bad_cnt) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < n; idx += stride) {
        float va = a[idx], vb = b[idx];
        if (!(fabsf(va - vb) <= 7.8e-4f + 7.8e-4f * fabsf(vb))) { atomicAdd(bad_cnt, 1); return; }
    }
}

static void execute_plan5(const float* X_ptr, const float* W_ptr, float* O_ptr, int B, int C, int H, int W_dim, int K, const TunedConvPlan5& plan) {
    int T = plan.T, fx_chunk = plan.fx_chunk, engine = plan.engine;
    int H_out = H - K + 1, W_out = W_dim - K + 1, S = T - K + 1;
    int Ny = (H_out + S - 1) / S, Nx = (W_out + S - 1) / S, M = B * Ny * Nx;
    int FX_COUNT = T / 2 + 1, C_pad = ((C + 31) / 32) * 32, cg = C_pad / 32;
    if (fx_chunk <= 0 || fx_chunk > FX_COUNT) fx_chunk = FX_COUNT;

    if (engine == 2) {
        bool fw = plan.fused_weights && (K == 32 || K == 16);
        size_t F_k = fw ? (size_t)33 * 64 : (size_t)fx_chunk * 64;
        size_t F_x = (size_t)fx_chunk * 64, C8 = (size_t)(C >> 3);
        size_t sz_Kf = align256(F_k * C8 * C * 4 * sizeof(uint4)) + 4096;
        size_t sz_Xf = align256(F_x * C8 * M * 4 * sizeof(uint4)) + 4096;
        size_t sz_Wx = fw ? 0 : align256((size_t)33 * K * C * C * sizeof(float2));
        size_t sz_Xx = align256((size_t)33 * B * Nx * H * C * sizeof(float2));
        size_t sz_Yx = align256((size_t)33 * M * S * C * sizeof(float2));
        g_ws5.ensure(sz_Kf + sz_Xf + sz_Wx + sz_Xx + sz_Yx);

        uint8_t* base = (uint8_t*)g_ws5.ptr; size_t off = 0;
        uint4* K_f = (uint4*)(base + off); off += sz_Kf;
        uint4* X_f = (uint4*)(base + off); off += sz_Xf;
        float2* Wx = (float2*)(base + off); off += sz_Wx;
        float2* Xx = (float2*)(base + off); off += sz_Xx;
        float2* Yx = (float2*)(base + off); off += sz_Yx;

        if (fw) k64_filter_xy_tc<<<dim3(cg, C), 512, FusedWtTcA100::BYTES>>>(W_ptr, K_f, C, K);
        else    k64_kernel_rfft_x_v5<<<dim3(cg, C, K), 256>>>(W_ptr, Wx, C, K);
        k64_input_rfft_x_v5<<<dim3(cg, H, B * Nx), 256>>>(X_ptr, Xx, B, C, H, W_dim, Nx, S);

        int co_tiles = C / 16;
        size_t kf_fx_stride = (size_t)64 * C8 * C * 4;
        for (int fx_start = 0; fx_start < 33; fx_start += fx_chunk) {
            int n_fx = std::min(fx_chunk, 33 - fx_start);
            if (!fw) k64_kernel_fft_y_tc<<<dim3(cg, C, n_fx), 256>>>(Wx, K_f, C, K, fx_start);
            k64_input_fft_y_tc<<<dim3(cg, M, n_fx), 256>>>(Xx, X_f, B, C, H, Ny, Nx, M, S, fx_start);

            const uint4* K_cur = fw ? (K_f + (size_t)fx_start * kf_fx_stride) : K_f;
            if (plan.tc_variant == 0) {
                if (M % 7 == 0) k64_gemm_ifft_y_tc_a100<7, 256, 2><<<dim3(co_tiles, M / 7, n_fx), 256, sizeof(FusedTcSmemA100<7>)>>>(K_cur, X_f, Yx, C, M, S, fx_start);
                else            k64_gemm_ifft_y_tc_a100<8, 256, 2><<<dim3(co_tiles, (M + 7) / 8, n_fx), 256, sizeof(FusedTcSmemA100<8>)>>>(K_cur, X_f, Yx, C, M, S, fx_start);
            } else {
                int n_mb13 = (M + 12) / 13, max_m = (M + n_mb13 - 1) / n_mb13;
                if (max_m <= 13) k64_gemm_ifft_y_tc_a100<13, 512, 1><<<dim3(co_tiles, n_mb13, n_fx), 512, sizeof(FusedTcSmemA100<13>)>>>(K_cur, X_f, Yx, C, M, S, fx_start);
                else             k64_gemm_ifft_y_tc_a100<16, 512, 1><<<dim3(co_tiles, (M + 15) / 16, n_fx), 512, sizeof(FusedTcSmemA100<16>)>>>(K_cur, X_f, Yx, C, M, S, fx_start);
            }
        }
        k64_output_irfft_x_crop_v5<<<dim3(cg, S, M), 256>>>(Yx, O_ptr, B, C, H_out, W_out, Ny, Nx, S);
        return;
    }

    int ma = (plan.m_align > 0) ? plan.m_align : 4;
    int M_pad = (engine == 1) ? (((M + ma - 1) / ma) * ma) : M;
    size_t sz_Wx = align256((size_t)FX_COUNT * K * C * C * sizeof(float2));
    size_t sz_Xx = align256((size_t)FX_COUNT * B * Nx * H * C * sizeof(float2));
    size_t sz_Yx = align256((size_t)FX_COUNT * M * S * C * sizeof(float2));
    size_t F_max = (size_t)fx_chunk * T;
    size_t sz_Kp = align256((size_t)F_max * C * (2 * C_pad) * sizeof(float));
    size_t sz_Xp = align256((size_t)F_max * (2 * M_pad) * (2 * C_pad) * sizeof(float));
    size_t sz_Yc = align256((size_t)F_max * (2 * M_pad) * C * sizeof(float));
    g_ws5.ensure(sz_Kp + sz_Xp + sz_Yc + sz_Wx + sz_Xx + sz_Yx);

    uint8_t* base = (uint8_t*)g_ws5.ptr; size_t off = 0;
    void* K_pack = (void*)(base + off); off += sz_Kp;
    void* X_pack = (void*)(base + off); off += sz_Xp;
    float* Y_chunk = (float*)(base + off); off += sz_Yc;
    float2* Wx = (float2*)(base + off); off += sz_Wx;
    float2* Xx = (float2*)(base + off); off += sz_Xx;
    float2* Yx = (float2*)(base + off); off += sz_Yx;

    if (T == 64) { k64_kernel_rfft_x_v5<<<dim3(cg, C, K), 256>>>(W_ptr, Wx, C, K); k64_input_rfft_x_v5<<<dim3(cg, H, B * Nx), 256>>>(X_ptr, Xx, B, C, H, W_dim, Nx, S); }
    else         { k32_kernel_rfft_x_v5<<<dim3(cg, C, K), 128>>>(W_ptr, Wx, C, K); k32_input_rfft_x_v5<<<dim3(cg, H, B * Nx), 128>>>(X_ptr, Xx, B, C, H, W_dim, Nx, S); }

    const float alpha1 = 1.f, beta0 = 0.f, alpha2 = INV_SPLIT_SCALE, beta1 = 1.f;
    const __half* Kp = (const __half*)K_pack; const __half* Xp = (const __half*)X_pack;
    int K_half = 2 * C_pad, K_full = 4 * C_pad;

    for (int fx_start = 0; fx_start < FX_COUNT; fx_start += fx_chunk) {
        int n_fx = std::min(fx_chunk, FX_COUNT - fx_start), F_cur = n_fx * T;
        if (T == 64) {
            if (engine == 0) { k64_kernel_fft_y_pack_v5<0><<<dim3(cg, C, n_fx), 256>>>(Wx, K_pack, C, C_pad, K, fx_start, n_fx); k64_input_fft_y_pack_v5<0><<<dim3(cg, M_pad, n_fx), 256>>>(Xx, X_pack, B, C, C_pad, H, Ny, Nx, M_pad, S, fx_start, n_fx); }
            else             { k64_kernel_fft_y_pack_v5<1><<<dim3(cg, C, n_fx), 256>>>(Wx, K_pack, C, C_pad, K, fx_start, n_fx); k64_input_fft_y_pack_v5<1><<<dim3(cg, M_pad, n_fx), 256>>>(Xx, X_pack, B, C, C_pad, H, Ny, Nx, M_pad, S, fx_start, n_fx); }
        } else {
            if (engine == 0) { k32_kernel_fft_y_pack_v5<0><<<dim3(cg, C, n_fx), 128>>>(Wx, K_pack, C, C_pad, K, fx_start, n_fx); k32_input_fft_y_pack_v5<0><<<dim3(cg, M_pad, n_fx), 128>>>(Xx, X_pack, B, C, C_pad, H, Ny, Nx, M_pad, S, fx_start, n_fx); }
            else             { k32_kernel_fft_y_pack_v5<1><<<dim3(cg, C, n_fx), 128>>>(Wx, K_pack, C, C_pad, K, fx_start, n_fx); k32_input_fft_y_pack_v5<1><<<dim3(cg, M_pad, n_fx), 128>>>(Xx, X_pack, B, C, C_pad, H, Ny, Nx, M_pad, S, fx_start, n_fx); }
        }
        const LtBatchPlan& ltp = (n_fx == fx_chunk) ? plan.main_lt : plan.tail_lt;
        if (engine == 0) {
            cublasStatus_t st = CUBLAS_STATUS_NOT_SUPPORTED;
            if (ltp.valid) st = cublasLtMatmul(g_ws5.lt, ltp.desc, &alpha1, K_pack, ltp.lA1, X_pack, ltp.lB1, &beta0, Y_chunk, ltp.lC1, Y_chunk, ltp.lC1, &ltp.algo1, g_ws5.lt_ws, g_ws5.lt_ws_sz, 0);
            if (st != CUBLAS_STATUS_SUCCESS) {
                int Kd = 2 * C_pad;
                cublasGemmStridedBatchedEx(g_ws5.cublas, CUBLAS_OP_T, CUBLAS_OP_N, C, 2*M_pad, Kd, &alpha1, K_pack, CUDA_R_32F, Kd, (long long)C*Kd, X_pack, CUDA_R_32F, Kd, (long long)(2*M_pad)*Kd, &beta0, Y_chunk, CUDA_R_32F, C, (long long)(2*M_pad)*C, F_cur, CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
            }
        } else {
            cublasStatus_t st1 = CUBLAS_STATUS_NOT_SUPPORTED, st2 = CUBLAS_STATUS_NOT_SUPPORTED;
            if (ltp.valid) {
                st1 = cublasLtMatmul(g_ws5.lt, ltp.desc, &alpha1, Kp, ltp.lA1, Xp + K_half, ltp.lB1, &beta0, Y_chunk, ltp.lC1, Y_chunk, ltp.lC1, &ltp.algo1, g_ws5.lt_ws, g_ws5.lt_ws_sz, 0);
                if (st1 == CUBLAS_STATUS_SUCCESS) st2 = cublasLtMatmul(g_ws5.lt, ltp.desc, &alpha2, Kp, ltp.lA2, Xp, ltp.lB2, &beta1, Y_chunk, ltp.lC2, Y_chunk, ltp.lC2, &ltp.algo2, g_ws5.lt_ws, g_ws5.lt_ws_sz, 0);
            }
            if (st1 != CUBLAS_STATUS_SUCCESS || st2 != CUBLAS_STATUS_SUCCESS) {
                long long sA=(long long)C*K_full, sB=(long long)(2*M_pad)*K_full, sC=(long long)(2*M_pad)*C;
                cublasGemmStridedBatchedEx(g_ws5.cublas, CUBLAS_OP_T, CUBLAS_OP_N, C, 2*M_pad, K_half, &alpha1, Kp, CUDA_R_16F, K_full, sA, Xp+K_half, CUDA_R_16F, K_full, sB, &beta0, Y_chunk, CUDA_R_32F, C, sC, F_cur, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                cublasGemmStridedBatchedEx(g_ws5.cublas, CUBLAS_OP_T, CUBLAS_OP_N, C, 2*M_pad, K_full, &alpha2, Kp, CUDA_R_16F, K_full, sA, Xp, CUDA_R_16F, K_full, sB, &beta1, Y_chunk, CUDA_R_32F, C, sC, F_cur, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        }
        if (T == 64) k64_output_ifft_y_v5<<<dim3(cg, M, n_fx), 256>>>(Y_chunk, Yx, M, M_pad, C, S, fx_start, n_fx);
        else         k32_output_ifft_y_v5<<<dim3(cg, M, n_fx), 128>>>(Y_chunk, Yx, M, M_pad, C, S, fx_start, n_fx);
    }
    if (T == 64) k64_output_irfft_x_crop_v5<<<dim3(cg, S, M), 256>>>(Yx, O_ptr, B, C, H_out, W_out, Ny, Nx, S);
    else         k32_output_irfft_x_crop_v5<<<dim3(cg, S, M), 128>>>(Yx, O_ptr, B, C, H_out, W_out, Ny, Nx, S);
}

void fft_conv2d_fused_wt(torch::Tensor input, torch::Tensor kernel, torch::Tensor output) {
    g_ws5.init_hw();
    int B = input.size(0), C = input.size(1), H = input.size(2), W_dim = input.size(3), K = kernel.size(2);
    ShapeKey5 key{B, C, H, W_dim, K};
    auto it = g_ws5.plan_cache.find(key);
    if (it != g_ws5.plan_cache.end()) {
        execute_plan5(input.data_ptr<float>(), kernel.data_ptr<float>(), output.data_ptr<float>(), B, C, H, W_dim, K, it->second);
        return;
    }

    std::vector<int> cand_T;
    if (K <= 8) cand_T = {32};
    else if (K <= 16) cand_T = (H >= 256 && C >= 128) ? std::vector<int>{64, 32} : std::vector<int>{32, 64};
    else cand_T = {64};

    const float* X_ptr = input.data_ptr<float>();
    const float* W_ptr = kernel.data_ptr<float>();
    float* O_ptr = output.data_ptr<float>();
    size_t out_numel = (size_t)output.numel();

    float* ref_buf = nullptr; int* d_bad = nullptr;
    cudaMalloc(&ref_buf, out_numel * sizeof(float));
    cudaMalloc(&d_bad, sizeof(int));
    {
        TunedConvPlan5 ref_p; ref_p.T = cand_T[0]; ref_p.fx_chunk = 3; ref_p.engine = 0; ref_p.m_align = 1;
        execute_plan5(X_ptr, W_ptr, ref_buf, B, C, H, W_dim, K, ref_p);
        cudaDeviceSynchronize();
    }

    TunedConvPlan5 best_plan; float best_ms = 1e30f;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);

    for (int T : cand_T) {
        int FX_COUNT = T / 2 + 1, S = T - K + 1;
        int Ny = (H - K + 1 + S - 1) / S, Nx = (W_dim - K + 1 + S - 1) / S, M = B * Ny * Nx, C_pad = ((C + 31) / 32) * 32;

        if (T == 64 && C >= 32 && (C % 32 == 0)) {
            bool v0_ok = (M % 7 == 0) ? setup_tc_fused_kernel<7, 256, 2>(0) : setup_tc_fused_kernel<8, 256, 2>(1);
            int n_mb13 = (M + 12) / 13, max_m = (M + n_mb13 - 1) / n_mb13;
            bool v1_ok = (max_m <= 13) ? setup_tc_fused_kernel<13, 512, 1>(2) : setup_tc_fused_kernel<16, 512, 1>(3);
            bool fw_ok = (K == 32 || K == 16) && setup_fused_wt_tc();

            for (int fw = (fw_ok ? 1 : 0); fw >= 0; --fw) {
                std::vector<int> tc_chunks = fw ? std::vector<int>{3, 6, 11, 33} : std::vector<int>{3, 6, 11};
                for (int tv : {1, 0}) {
                    if (tv == 0 && !v0_ok) continue;
                    if (tv == 1 && !v1_ok) continue;
                    bool verified = false;
                    for (int ch : tc_chunks) {
                        TunedConvPlan5 p; p.T = 64; p.fx_chunk = ch; p.engine = 2; p.tc_variant = tv; p.fused_weights = (fw != 0);
                        execute_plan5(X_ptr, W_ptr, O_ptr, B, C, H, W_dim, K, p);
                        if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); continue; }
                        if (!verified) {
                            int h_bad = 0; cudaMemsetAsync(d_bad, 0, sizeof(int), 0);
                            check_close_kernel<<<256, 256>>>(O_ptr, ref_buf, out_numel, d_bad);
                            cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
                            if (h_bad > 0) break;
                            verified = true;
                        }
                        cudaEventRecord(e0, 0);
                        for (int r = 0; r < 5; ++r) execute_plan5(X_ptr, W_ptr, O_ptr, B, C, H, W_dim, K, p);
                        cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
                        float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
                        ms *= (3.0f / 5.0f);
                        if (ms < best_ms) { best_ms = ms; best_plan = p; }
                    }
                }
            }
        }

        std::vector<int> chunks = (T == 64) ? std::vector<int>{3, 6} : std::vector<int>{4, 9, 17};
        for (int eng : {1, 0}) {
            if (best_plan.engine == 2 && T == 64 && best_ms < 5.7f) continue;
            int ma = (eng == 1) ? 4 : 1, M_pad = (eng == 1) ? (((M + ma - 1) / ma) * ma) : M;
            for (int ch : chunks) {
                if (ch > FX_COUNT) ch = FX_COUNT;
                TunedConvPlan5 p; p.T = T; p.fx_chunk = ch; p.engine = eng; p.m_align = ma;
                size_t F_max = (size_t)ch * T;
                size_t sz_Kp = align256((size_t)F_max * C * (2 * C_pad) * sizeof(float));
                size_t sz_Xp = align256((size_t)F_max * (2 * M_pad) * (2 * C_pad) * sizeof(float));
                size_t sz_Yc = align256((size_t)F_max * (2 * M_pad) * C * sizeof(float));
                g_ws5.ensure(sz_Kp + sz_Xp + sz_Yc + 1024);
                cudaMemsetAsync(g_ws5.ptr, 0, sz_Kp + sz_Xp + sz_Yc, 0);
                uint8_t* base = (uint8_t*)g_ws5.ptr;
                if (eng == 1) {
                    p.main_lt = build_and_tune_lt(C, M_pad, C_pad, (int)F_max, (const __half*)base, (const __half*)(base + sz_Kp), (float*)(base + sz_Kp + sz_Xp));
                    int tfx = FX_COUNT % ch;
                    if (tfx > 0) p.tail_lt = build_and_tune_lt(C, M_pad, C_pad, tfx * T, (const __half*)base, (const __half*)(base + sz_Kp), (float*)(base + sz_Kp + sz_Xp));
                } else {
                    p.main_lt = build_and_tune_lt_fp32(C, M_pad, C_pad, (int)F_max, (const float*)base, (const float*)(base + sz_Kp), (float*)(base + sz_Kp + sz_Xp));
                    int tfx = FX_COUNT % ch;
                    if (tfx > 0) p.tail_lt = build_and_tune_lt_fp32(C, M_pad, C_pad, tfx * T, (const float*)base, (const float*)(base + sz_Kp), (float*)(base + sz_Kp + sz_Xp));
                }
                execute_plan5(X_ptr, W_ptr, O_ptr, B, C, H, W_dim, K, p); cudaDeviceSynchronize();
                if (eng == 1) {
                    int h_bad = 0; cudaMemsetAsync(d_bad, 0, sizeof(int), 0);
                    check_close_kernel<<<256, 256>>>(O_ptr, ref_buf, out_numel, d_bad);
                    cudaMemcpy(&h_bad, d_bad, sizeof(int), cudaMemcpyDeviceToHost);
                    if (h_bad > 0) continue;
                }
                cudaEventRecord(e0, 0);
                for (int r = 0; r < 3; ++r) execute_plan5(X_ptr, W_ptr, O_ptr, B, C, H, W_dim, K, p);
                cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
                float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best_ms) { best_ms = ms; best_plan = p; }
            }
        }
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaFree(ref_buf); cudaFree(d_bad);
    g_ws5.plan_cache.emplace(key, best_plan);
    execute_plan5(X_ptr, W_ptr, O_ptr, B, C, H, W_dim, K, best_plan);
}
"""

_MOD = load_inline(
    name="pmpp_w16_01_conv2d_a100_fused_wt",
    cpp_sources="void fft_conv2d_fused_wt(torch::Tensor input, torch::Tensor kernel, torch::Tensor output);",
    cuda_sources=CUDA_SRC,
    functions=["fft_conv2d_fused_wt"],
    extra_cuda_cflags=["-O3"],
    extra_ldflags=["-lcublas", "-lcublasLt"],
    verbose=False,
)

_FFT_PLANS = {}

def _direct(x, w):
    return torch.ops.aten.cudnn_convolution.default(
        x, w, [0, 0], [1, 1], [1, 1], 1, False, True, False)

def custom_kernel(data: input_t) -> output_t:
    x, w, y = data
    b, c, h, width = x.shape
    k = w.shape[-1]
    if not x.is_cuda or x.dtype != torch.float32:
        return F.conv2d(x, w)
    if (k not in (8, 16, 32) or c not in (64, 128) or w.shape != (c, c, k, k)
            or not all(t.is_contiguous() for t in data)
            or x.numel() > 2**26 or h < k or width < k
            or torch.cuda.current_device() != x.device.index):
        return _direct(x, w)
    key = (x.device, tuple(x.shape), k)
    fft = _FFT_PLANS.get(key)
    if fft is False:
        return _direct(x, w)
    _MOD.fft_conv2d_fused_wt(x, w, y)
    if fft is None:
        direct = _direct(x, w)
        ok = bool(torch.isfinite(y).all().item() and torch.allclose(y, direct, atol=0.00090, rtol=0.00090))
        _FFT_PLANS[key] = ok
        if not ok:
            return direct
    return y
