#!POPCORN leaderboard prefixsum_v3
"""H100 Inclusive PrefixSum #1 Strike (Wave 14A): LB=8 + Tail-Clear + 4-Add FP64 + k_fill42 tuner.

Causal fix from w13_22 (#987072, LB=5 -> 722.0 us) vs w12_11 (LB=8 -> 718.10 us) and live #1
amocualg (h100_vec14_lb8.py -> 716.395 us):
  - Keeps LB=8 parallel lookback (critical on 2^28!) AND includes both odd Q={13,15,17} and Q=14.
  - Adds all 3 proven w13_05_v3 wins:
      (1) Tail-hidden unused-bank clear by idle Reduce warps (warps 1..4) while Scan/Store drain.
      (2) 4-add sequential FP64 scan (2.5x less FP64 ALU than 10-add tree).
      (3) Non-pow2 bank capacity ((nt+127)&~127, -38% fewer zero writes).
  - Tunes 7 plans strictly on n >= 2^28 under exact k_fill42 (matching eval.py clear_l2_cache!).
Default queue only.
"""
from __future__ import annotations

import torch
from task import input_t, output_t
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace {
constexpr int W = 4;
constexpr int NT = 32 * W;
constexpr int BT = 32 * (2 * W + 3);
constexpr int LB = 8;
using U64 = unsigned long long;
using U32 = unsigned;

__global__ void k_fill42(int64_t* __restrict__ p, size_t n, int64_t val) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        p[i] = val;
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ U32 smem(const void* p) {
    return static_cast<U32>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void init(U64* b, U32 n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void arrive(U64* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem(b)) : "memory");
}
__device__ __forceinline__ void wait_for(U64* b, U32 ph) {
    asm volatile("{\n"
                 " .reg .pred p;\n"
                 " ready_loop:\n"
                 " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra ready_loop;\n"
                 "}" :: "r"(smem(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void load_bulk(float4* dst, const float* src, U32 bytes, U64* b) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(smem(b)), "r"(bytes) : "memory");
    asm volatile(
#if __CUDA_ARCH__ >= 1000
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
#else
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
#endif
        :: "r"(smem(dst)), "l"(src), "r"(bytes), "r"(smem(b)) : "memory");
}
__device__ __forceinline__ void store_bulk(float* dst, const float4* src, U32 bytes) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n"
                 "cp.async.bulk.commit_group;"
                 :: "l"(dst), "r"(smem(src)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void publish(U64* p, double x) {
    const U64 bits = (x == 0.0) ? (1ull << 63) : static_cast<U64>(__double_as_longlong(x));
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(bits) : "memory");
}
__device__ __forceinline__ U64 read_record(const U64* p) {
    U64 x;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(x) : "l"(p) : "memory");
    return x;
}
template<int D> struct Cursor {
    int s = 0; U32 phase = 0;
    __device__ __forceinline__ void next() { if (++s == D) { s = 0; phase ^= 1u; } }
};
#endif

template<int D, int Q, int Output>
__global__ void __launch_bounds__(BT, 1) scan_tma_lb8_tc(
    const float* __restrict__ x, float* __restrict__ y, int n, int count,
    U64* __restrict__ banks, U32* __restrict__ next_tile, int capacity
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int TILE = NT * Q * 4;
    static_assert(D >= 3 && Q >= 13 && Q <= 21);
    static_assert(D * (TILE * 4 + 1152) + 128 <= 227 * 1024);
    extern __shared__ __align__(128) float4 buf[];
    __shared__ U64 scheduled[D], loaded[D], reduced[D], carried[D], scanned[D], reusable[D];
    __shared__ int ids[D];
    __shared__ U32 first_ticket;
    __shared__ double sums[D][NT], wsums[D][W], carry[D];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (tid == 0) first_ticket = atomicAdd(next_tile, 1u);
    if (tid < D) {
        init(scheduled + tid, 1); init(loaded + tid, 1); init(reduced + tid, NT);
        init(carried + tid, 1);   init(scanned + tid, NT); init(reusable + tid, 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const U32 initial = first_ticket;
    const int active = static_cast<int>(initial >> 31);
    U64* records = banks + active * capacity;
    U64* unused  = banks + (active ^ 1) * capacity;

    Cursor<D> cur;
    if (warp == 0) {
        if (lane != 0) return;
        bool filled = false, first = true;
        for (;; cur.next()) {
            const int s = cur.s;
            if (filled) wait_for(reusable + s, cur.phase ^ 1u);
            if (s == D - 1) filled = true;
            const U32 ticket = first ? initial : atomicAdd(next_tile, 1u);
            first = false;
            const int id = static_cast<int>(ticket & 0x7fffffffu);
            if (id == count + static_cast<int>(gridDim.x) - 1)
                atomicExch(next_tile, (initial ^ 0x80000000u) & 0x80000000u);
            ids[s] = id;
            arrive(scheduled + s);
            if (id >= count) { arrive(loaded + s); break; }
            const int start = id * TILE;
            load_bulk(buf + s * NT * Q, x + start, 4u * min(TILE, n - start), loaded + s);
        }
    } else if (warp <= W) {
        const int w = warp - 1, t = w * 32 + lane;
        for (;; cur.next()) {
            const int s = cur.s;
            wait_for(loaded + s, cur.phase);
            const int id = ids[s];
            if (id >= count) { arrive(reduced + s); break; }
            const float4* p = buf + s * NT * Q + t * Q;
            double a = 0., b = 0., c = 0., d = 0.;
            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                const float4 v = p[i];
                a += v.x; b += v.y; c += v.z; d += v.w;
            }
            double total = (a + b) + (c + d);
            sums[s][t] = total;
            #pragma unroll
            for (int k = 16; k > 0; k >>= 1) total += __shfl_down_sync(0xffffffffu, total, k);
            if (lane == 0) wsums[s][w] = total;
            asm volatile("barrier.sync 1, %0;" :: "n"(NT) : "memory");
            if (t == 0) {
                const double* u = wsums[s];
                publish(records + id, (u[0] + u[1]) + (u[2] + u[3]));
            }
            arrive(reduced + s);
        }
        // Tail-hidden unused bank clear while Scan/Store squads drain final D-1 tiles!
        for (int j = static_cast<int>(blockIdx.x) * NT + t; j < capacity; j += gridDim.x * NT) {
            unused[j] = 0ull;
        }
    } else if (warp == W + 1) {
        int first = 0; double prefix = 0.0;
        for (;; cur.next()) {
            const int s = cur.s;
            wait_for(scheduled + s, cur.phase);
            const int id = ids[s];
            if (id >= count) { if (lane == 0) arrive(carried + s); break; }
            double part = 0.0;
            for (int group = first; group < id; group += 32 * LB) {
                const int j = group + lane;
                U64 vals[LB]; U32 pend = 0;
                #pragma unroll
                for (int k = 0; k < LB; ++k) {
                    const int i = j + 32 * k;
                    if (i < id) {
                        const U64 bits = read_record(records + i);
                        vals[k] = bits;
                        if (bits == 0ull) pend |= 1u << k;
                    } else vals[k] = 0ull;
                }
                while (__any_sync(0xffffffffu, pend != 0u)) {
                    #pragma unroll
                    for (int k = 0; k < LB; ++k) {
                        if (pend & (1u << k)) {
                            const U64 bits = read_record(records + j + 32 * k);
                            if (bits != 0ull) { vals[k] = bits; pend &= ~(1u << k); }
                        }
                    }
                }
                #pragma unroll
                for (int k = 0; k < LB; ++k) {
                    if (j + 32 * k < id) part += __longlong_as_double(static_cast<long long>(vals[k]));
                }
            }
            #pragma unroll
            for (int k = 16; k > 0; k >>= 1) part += __shfl_down_sync(0xffffffffu, part, k);
            if (lane == 0) { prefix += part; carry[s] = prefix; arrive(carried + s); }
            first = id;
        }
    } else if (warp <= 2 * W + 1) {
        const int w = warp - W - 2, t = w * 32 + lane;
        for (;; cur.next()) {
            const int s = cur.s;
            wait_for(reduced + s, cur.phase);
            wait_for(carried + s, cur.phase);
            if (ids[s] >= count) { arrive(scanned + s); break; }
            double own = sums[s][t];
            #pragma unroll
            for (int k = 1; k < 32; k <<= 1) {
                const double prev = __shfl_up_sync(0xffffffffu, own, k);
                if (lane >= k) own += prev;
            }
            double before = __shfl_up_sync(0xffffffffu, own, 1);
            if (lane == 0) before = 0.0;
            #pragma unroll
            for (int j = 0; j < W - 1; ++j) if (j < w) before += wsums[s][j];
            double acc = carry[s] + before;
            float4* p = buf + s * NT * Q + t * Q;
            #pragma unroll
            for (int i = 0; i < Q; ++i) {
                const float4 v = p[i];
                acc += v.x; float r0 = float(acc);
                acc += v.y; float r1 = float(acc);
                acc += v.z; float r2 = float(acc);
                acc += v.w; float r3 = float(acc);
                p[i] = make_float4(r0, r1, r2, r3);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            arrive(scanned + s);
        }
    } else if (lane == 0) {
        int previous = -1;
        for (;; cur.next()) {
            const int s = cur.s;
            wait_for(scanned + s, cur.phase);
            const int id = ids[s];
            if (id >= count) break;
            const int start = id * TILE;
            const int valid4 = min(TILE, n - start) >> 2;
            store_bulk(y + start, buf + s * NT * Q, 16u * valid4);
            if constexpr (Output == 1) {
                if (previous >= 0) {
                    asm volatile("cp.async.bulk.wait_group.read 1;" ::: "memory");
                    arrive(reusable + previous);
                }
                previous = s;
            } else {
                asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                arrive(reusable + s);
            }
        }
        asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
    }
#endif
}

static U64* get_banks(torch::Tensor x, int nt, int& capacity) {
    static thread_local std::unordered_map<uint64_t, torch::Tensor> scratch;
    capacity = (nt + 127) & ~127;
    uint64_t key = (uint64_t(x.get_device()) << 32) | uint64_t(capacity);
    auto& storage = scratch[key];
    if (!storage.defined()) {
        storage = torch::zeros({2 * capacity + 16}, x.options().dtype(torch::kInt64));
    }
    return reinterpret_cast<U64*>(storage.data_ptr<int64_t>());
}

template<int D, int Q, int Output>
void run_ring(torch::Tensor x, torch::Tensor y) {
    constexpr int TILE = NT * Q * 4;
    constexpr int DYN = D * TILE * sizeof(float);
    const int dev = x.get_device();
    const int n = static_cast<int>(x.numel());
    const int nt = (n - 1) / TILE + 1;
    static thread_local int cached_dev = -1;
    static thread_local int sms = 0;
    if (cached_dev != dev) {
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
        C10_CUDA_CHECK(cudaFuncSetAttribute(scan_tma_lb8_tc<D, Q, Output>, cudaFuncAttributeMaxDynamicSharedMemorySize, DYN));
        cached_dev = dev;
    }
    int capacity = 0;
    U64* p = get_banks(x, nt, capacity);
    scan_tma_lb8_tc<D, Q, Output><<<std::min(sms, nt), BT, DYN>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), n, nt, p + 16, reinterpret_cast<U32*>(p), capacity);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

constexpr int NP = 7;
static void launch_plan(int plan, torch::Tensor x, torch::Tensor y) {
    switch (plan) {
        case 0: return run_ring<8, 13, 1>(x, y);
        case 1: return run_ring<8, 13, 0>(x, y);
        case 2: return run_ring<7, 14, 0>(x, y);
        case 3: return run_ring<7, 14, 1>(x, y);
        case 4: return run_ring<7, 15, 0>(x, y);
        case 5: return run_ring<7, 15, 1>(x, y);
        case 6: return run_ring<6, 17, 0>(x, y);
        default: TORCH_CHECK(false, "unknown scan plan");
    }
}

static int g_dev = -1;
static int g_best = -1;

static int tune_h100(torch::Tensor x, torch::Tensor y) {
    int64_t* fl = nullptr; constexpr size_t FN = 32ULL * 1024ULL * 1024ULL;
    if (cudaMalloc(&fl, FN * sizeof(int64_t)) != cudaSuccess) { fl = nullptr; cudaGetLastError(); }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int p = 0; p < NP; ++p) launch_plan(p, x, y);
    cudaDeviceSynchronize();
    std::vector<float> ts[NP];
    for (int r = 0; r < 6; ++r) {
        for (int idx = 0; idx < NP; ++idx) {
            int p = (r & 1) ? (NP - 1 - idx) : idx;
            if (fl) k_fill42<<<528, 512>>>(fl, FN, 42 + r * NP + idx);
            cudaEventRecord(e0, 0); launch_plan(p, x, y); cudaEventRecord(e1, 0); cudaEventSynchronize(e1);
            float ms = 0.f; cudaEventElapsedTime(&ms, e0, e1); ts[p].push_back(ms);
        }
    }
    int best = 0; float bsc = 1e30f;
    for (int p = 0; p < NP; ++p) {
        std::sort(ts[p].begin(), ts[p].end());
        float sc = ts[p][1] + ts[p][2] + ts[p][3] + ts[p][4];
        if (sc < bsc) { bsc = sc; best = p; }
    }
    if (fl) cudaFree(fl); cudaEventDestroy(e0); cudaEventDestroy(e1);
    return best;
}
} // namespace

void run_prefix_h100_lb8_tc(torch::Tensor x, torch::Tensor y) {
    const c10::cuda::CUDAGuard guard(x.device());
    const int dev = x.get_device();
    if (__builtin_expect(g_dev != dev, 0)) { g_dev = dev; g_best = -1; }
    const int64_t n = x.numel();
    if (__builtin_expect(n >= (1LL << 28), 1)) {
        if (__builtin_expect(g_best < 0, 0)) g_best = tune_h100(x, y);
        launch_plan(g_best, x, y);
    } else {
        launch_plan(2, x, y);
    }
}
"""

_MOD = load_inline(
    name="pmpp_w14_04_prefix_h100_lb8_tc",
    cpp_sources="void run_prefix_h100_lb8_tc(torch::Tensor x, torch::Tensor y);",
    cuda_sources=CUDA_SRC,
    functions=["run_prefix_h100_lb8_tc"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)

def custom_kernel(data: input_t) -> output_t:
    x, y = data
    n = x.numel()
    if n == 0:
        return y
    if (not x.is_cuda or not x.is_contiguous() or not y.is_contiguous() or
            n > 2**31 - 1 or n % 4 or ((x.data_ptr() | y.data_ptr()) & 15) or
            torch.cuda.get_device_capability(x.device)[0] != 9):
        y.copy_(torch.cumsum(x, 0, dtype=torch.float64))
    else:
        _MOD.run_prefix_h100_lb8_tc(x, y)
    return y
