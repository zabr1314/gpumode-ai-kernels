#!POPCORN leaderboard sort_v3
"""L4 Sort (Wave 9A Shot 3): Tag16-RegLow Group + 4-bit Expand (launch_bounds 512,2) + Cold-Row Split + evict_first on x/y + uint4 slice loads.

Built cleanly on our H100 World #1 base (dec16_w2_sort_h100_early_overlap.py, 891.8 us Secret):
1. Keeps proven 32K Group (4 slices, contiguous row reads, early-event pinned D2H overlap) unchanged
   as a clean A/B control isolating Expand acceleration.
2. Upgrades Expand from 5-bit (6 keys/word, 45 KiB SMEM, 22 rounds, div-by-6) to 4-bit packed nibbles
   (8 keys/word, 32 KiB SMEM, 16 rounds -> -27.3% warp scans, zero division `d >> 3`, SIMD byte-prefix
   `which4` via `__popc`, `__launch_bounds__(512, 3)`).
3. Retains exact in-CTA 8x8192 uint32 carry repair (reusing the 32 KiB hist SMEM) for any row with
   >= 16 identical keys (every 4-bit nibble carry strictly decreases weight4 by 14 or 15).
4. Splits cold rows (`0 < count <= 8192`, ~392 rows / ~1.57M keys on 100M N(0,1)) into a separate
   zero-bloat `expand_cold` kernel using `cub::BlockRadixSort<uint16_t, 512, 16>::SortBlockedToStriped`
   (2 radix passes in SMEM, 100% coalesced output, skipping 65,536-bin histogram scan completely!).
   Hot rows (`count > 8192`) and cold rows (`0 < count <= 8192`) are strictly disjoint and exhaustive.
"""
from task import input_t, output_t
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cstdint>

namespace {
using U = uint32_t;
using LowBits = uint16_t;
constexpr U B = 1024, CT = 512, NW = CT / 32;
constexpr U SPAN = 1u << 26, NEG = 0x3f800000u, POS = 0xbc800000u;
constexpr U SHIFT = 16, WIDTH = 1u << SHIFT, HALF = SPAN / WIDTH, ROWS = 2 * HALF;
constexpr U FIELDS = 8, BITS = 4, STRIPE = 32, STAGE = 1024, SLICES = 4;
constexpr U ROUND_KEYS = NW * STRIPE * FIELDS, ROUNDS = WIDTH / ROUND_KEYS;
constexpr U WORDS = ROUNDS * STRIPE, HIST_BYTES = WORDS * NW * sizeof(U);
constexpr U COLD_LIMIT = 8192;
constexpr U BAD = 0xffffffffu;
static_assert(ROWS == 2 * B && WIDTH == 65536 && B == 1024);
static_assert(ROUNDS == 16 && WORDS == 512 && HIST_BYTES == 32768 && HIST_BYTES == 8192 * sizeof(U));
static_assert(STRIPE * FIELDS == 256 && STAGE % 4 == 0);

__device__ __forceinline__ U encode(float x) {
    U u = __float_as_uint(x);
    return u ^ ((0u - (u >> 31)) | 0x80000000u);
}
__device__ __forceinline__ float decode(U key) {
    return __uint_as_float(key ^ (((key >> 31) - 1u) | 0x80000000u));
}
__host__ __device__ inline U delta(U key) {
    return key - ((key >> 31) ? POS : NEG);
}

// 4-bit nibble packing: keys 0..3 in low nibbles of bytes 0..3; keys 4..7 in high nibbles of bytes 0..3.
__host__ __device__ inline U increment4(U d) {
    return 1u << (((d & 3u) << 3) + (d & 4u));
}
__host__ __device__ inline U weight4(U w) {
    U p = (w & 0x0f0f0f0fu) + ((w >> 4) & 0x0f0f0f0fu);
    return (p * 0x01010101u) >> 24;
}
__host__ __device__ inline U prefix4(U w, U h) {
    return ((w >> (4u * h)) & 0x0f0f0f0fu) * 0x01010101u;
}
__host__ __device__ inline U which4(U p, U k) {
    U markers = (0x80808080u + k * 0x01010101u - p) & 0x80808080u;
#if defined(__CUDA_ARCH__)
    return __popc(markers);
#else
    return ((markers >> 7) * 0x01010101u) >> 24;
#endif
}

__host__ __device__ inline U room(U n) { return (n + 15u) / 16u; }
__host__ __device__ inline U place(U key, U i, U neg, U pos) {
    return i + (key < NEG ? 0u : (key < POS ? neg : neg + pos));
}
__host__ __device__ inline bool ok(U n, U rest, U neg, U pos) {
    return rest <= room(n) && rest + neg + pos == n;
}
__host__ __device__ inline U group_of(U key) {
    U d = delta(key);
    return d < SPAN ? (key >> 31) * HALF + (d >> SHIFT) : ROWS;
}
__host__ __device__ inline U lower(U row) {
    return (row >= HALF ? POS : NEG) + (row % HALF) * WIDTH;
}
__host__ __device__ inline U slice(U i) {
    return (i ^ (i >> 4) ^ (i >> 8) ^ (i >> 12)) & (SLICES - 1);
}
__host__ __device__ inline U work_row(U i) {
    U e = (0x01237456u >> ((i >> 8) * 4)) & 15;
    U j = e * 128 + ((i >> 1) & 127);
    return (i & 1) ? HALF + j : HALF - 1 - j;
}
__host__ __device__ inline U unit(U n) {
    constexpr U q = 16384 * SLICES * 8;
    return ((n + q - 1) / q) * 8;
}
__host__ __device__ inline U storage(U n) { return 2 * 125 * 128 * SLICES * unit(n); }

struct Layout {
    U begin, capacity;
    __host__ __device__ Layout(U row, U s, U scale) {
        U r = row < HALF ? HALF - 1u - row : row;
        U e = (r >> 7) & 7;
        U w = U(0x14281d1109050302ull >> (8 * e)) & 255;
        U prev = U(0x694124130a050200ull >> (8 * e)) & 255;
        capacity = w * scale;
        begin = (((r >> 10) * 125u + prev) * 128u + (r & 127u) * w) * SLICES * scale + s * capacity;
    }
    __host__ __device__ U reserve(U start, U len) const {
        return start <= capacity && len <= capacity - start ? begin + start : BAD;
    }
};
using Pair = unsigned long long;
__host__ __device__ inline Pair pack(U a, U b) { return Pair(a) | (Pair(b) << 32); }
__host__ __device__ inline U part(Pair p, U j) { return U(p >> (32 * j)); }

struct Emit {
    U pad, head, full, tail;
    __host__ __device__ Emit(U off, U n) {
        pad = off & 3u;
        head = (4u - pad) & 3u;
        if (head > n) head = n;
        full = (n - head) / 4;
        tail = (n - head) % 4;
    }
    __host__ __device__ U edge(U lane) const {
        return lane < head ? lane : 4 * full + lane;
    }
};

struct alignas(32) Meta {
    // First 20 bytes copied async to host pinned h_status[5]: rest, neg, pos, invalid, cold_n
    U rest, neg, pos, invalid, cold_n, before, between, unused;
    Pair counts[SLICES][B];
    U start[ROWS];
    U row_count[ROWS];
    uint16_t cold_rows[ROWS];
    __host__ __device__ U get(U s, U row) const {
        return part(counts[s][row >> 1], row & 1);
    }
};

__device__ __forceinline__ U scan_warp(U x, U lane) {
    #pragma unroll
    for (U shift = 1; shift < 32; shift <<= 1) {
        U other = __shfl_up_sync(0xffffffffu, x, shift);
        if (lane >= shift) x += other;
    }
    return x;
}

template<U WARPS>
__device__ __forceinline__ U scan_block(U x, U* w) {
    U lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    U end = scan_warp(x, lane);
    if (lane == 31) w[warp] = end;
    __syncthreads();
    if (!warp) {
        U a = lane < WARPS ? w[lane] : 0u;
        U b = scan_warp(a, lane);
        __syncwarp();
        if (lane < WARPS) w[lane] = b;
    }
    __syncthreads();
    return end + (warp ? w[warp - 1] : 0);
}

__host__ __device__ inline U payload_pair(U a, U b) {
    return (a & 65535u) | (b << 16);
}
__host__ __device__ inline U tag_of(U row, U rank) {
    return (row << 16) | rank;
}
__host__ __device__ inline U coarse_tag(U tag, U low) {
    return (tag & 0xffff0000u) | (low & 65535u);
}

__device__ __forceinline__ uint64_t mk_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ float4 ld_f4_evict(const float4* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    float4 v;
    (void)pol;
    asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
#else
    (void)pol;
    return *p;
#endif
}

template<U TILE>
__device__ __forceinline__ U classify(U key, U* bins, U* staging) {
    U row = group_of(key), idx = atomicAdd(bins + row, 1u);
    if (row == ROWS) {
        staging[TILE - 1 - idx] = key;
        if (key < POS) atomicAdd(bins + ROWS + 1 + U(key >= NEG), 1u);
    }
    return tag_of(row, idx);
}

template<U ITEMS>
__global__ void __launch_bounds__(1024, 1) group_keys(
    const float* __restrict__ x, U n, LowBits* __restrict__ coarse, U* __restrict__ sparse, Meta* m
) {
    constexpr U TILE = B * ITEMS;
    static_assert(TILE < 65536 && ROWS < 65535 && ITEMS % 4 == 0);
    extern __shared__ U staging[];
    __shared__ U bins[ROWS + 3], start[ROWS + 1], origin[ROWS + 1], w[B / 32];
    U t = threadIdx.x, base = blockIdx.x * TILE, len = n - base;
    bins[t] = bins[t + B] = 0;
    if (t < 3) bins[t + ROWS] = 0;
    U tags[ITEMS];
    U* payload = staging + TILE;
    __syncthreads();
    if (len >= TILE) {
        const uint64_t evict_pol = mk_evict_first();
        const float4* src = reinterpret_cast<const float4*>(x + base);
        #pragma unroll
        for (U i = 0; i < ITEMS / 4; ++i) {
            float4 v = ld_f4_evict(src + t + B * i, evict_pol);
            U a = encode(v.x), b = encode(v.y), c = encode(v.z), d = encode(v.w);
            payload[t + B * (2 * i)] = payload_pair(a, b);
            payload[t + B * (2 * i + 1)] = payload_pair(c, d);
            tags[4 * i] = classify<TILE>(a, bins, staging);
            tags[4 * i + 1] = classify<TILE>(b, bins, staging);
            tags[4 * i + 2] = classify<TILE>(c, bins, staging);
            tags[4 * i + 3] = classify<TILE>(d, bins, staging);
        }
    } else {
        #pragma unroll
        for (U i = 0; i < ITEMS / 2; ++i) {
            U p = t + B * 2 * i;
            U a = p < len ? encode(x[base + p]) : 0;
            U b = p + B < len ? encode(x[base + p + B]) : 0;
            payload[t + B * i] = payload_pair(a, b);
            tags[2 * i] = p < len ? classify<TILE>(a, bins, staging) : BAD;
            tags[2 * i + 1] = p + B < len ? classify<TILE>(b, bins, staging) : BAD;
        }
    }
    __syncthreads();
    U ca = bins[2 * t], cb = bins[2 * t + 1];
    U off = scan_block<B / 32>(ca + cb, w) - ca - cb;
    U s = slice(blockIdx.x);
    Pair prev = (ca | cb) ? atomicAdd(&m->counts[s][t], pack(ca, cb)) : 0;
    #pragma unroll
    for (U j = 0; j < 2; ++j) {
        U row = 2 * t + j, count = j ? cb : ca;
        start[row] = off;
        if (count) {
            U dst = part(prev, j);
            U loc = Layout(row, s, unit(n)).reserve(dst, count);
            origin[row] = loc == BAD ? BAD : loc + TILE - off;
        }
        off += count;
    }
    if (!t) {
        U count = bins[ROWS];
        U loc = count ? atomicAdd(&m->rest, count) : 0;
        origin[ROWS] = loc + count <= room(n) ? loc : BAD;
    }
    if (t == 1 && bins[ROWS + 1]) atomicAdd(&m->before, bins[ROWS + 1]);
    if (t == 2 && bins[ROWS + 2]) atomicAdd(&m->between, bins[ROWS + 2]);
    __syncthreads();
    #pragma unroll
    for (U i = 0; i < ITEMS / 2; ++i) {
        U lows = payload[t + B * i];
        #pragma unroll
        for (U j = 0; j < 2; ++j) {
            U tag = tags[2 * i + j], row = tag >> 16;
            if (row < ROWS) {
                U pos = start[row] + (tag & 65535u);
                staging[pos] = coarse_tag(tag, lows >> (16 * j));
            }
        }
    }
    U tail = bins[ROWS], sparse_base = origin[ROWS];
    if (sparse_base != BAD) {
        for (U p = t; p < tail; p += B) sparse[sparse_base + p] = staging[TILE - 1 - p];
    }
    __syncthreads();
    U central = w[31];
    #pragma unroll 4
    for (U i = 0; i < ITEMS; ++i) {
        U p = t + B * i;
        if (p < central) {
            U key = staging[p], dst = origin[key >> 16];
            if (dst != BAD) coarse[dst + p - TILE] = LowBits(key);
        }
    }
}


template<U ITEMS>
__global__ void __launch_bounds__(1024, 1) group_keys_reglow(
    const float* __restrict__ x, U n, LowBits* __restrict__ coarse, U* __restrict__ sparse, Meta* m
) {
    constexpr U TILE = B * ITEMS;
    static_assert(TILE < 65536 && ROWS < 65535 && ITEMS % 4 == 0);
    extern __shared__ U staging[];
    __shared__ U bins[ROWS + 3], start[ROWS + 1], origin[ROWS + 1], w[B / 32];
    U t = threadIdx.x, base = blockIdx.x * TILE, len = n - base;
    bins[t] = bins[t + B] = 0;
    if (t < 3) bins[t + ROWS] = 0;
    U tags[ITEMS];
    U lows[ITEMS / 2];
    __syncthreads();
    if (len >= TILE) {
        const uint64_t evict_pol = mk_evict_first();
        const float4* src = reinterpret_cast<const float4*>(x + base);
        #pragma unroll
        for (U i = 0; i < ITEMS / 4; ++i) {
            float4 v = ld_f4_evict(src + t + B * i, evict_pol);
            U a = encode(v.x), b = encode(v.y), c = encode(v.z), d = encode(v.w);
            lows[2 * i] = payload_pair(a, b);
            lows[2 * i + 1] = payload_pair(c, d);
            tags[4 * i] = classify<TILE>(a, bins, staging);
            tags[4 * i + 1] = classify<TILE>(b, bins, staging);
            tags[4 * i + 2] = classify<TILE>(c, bins, staging);
            tags[4 * i + 3] = classify<TILE>(d, bins, staging);
        }
    } else {
        #pragma unroll
        for (U i = 0; i < ITEMS / 2; ++i) {
            U p = t + B * 2 * i;
            U a = p < len ? encode(x[base + p]) : 0;
            U b = p + B < len ? encode(x[base + p + B]) : 0;
            lows[i] = payload_pair(a, b);
            tags[2 * i] = p < len ? classify<TILE>(a, bins, staging) : BAD;
            tags[2 * i + 1] = p + B < len ? classify<TILE>(b, bins, staging) : BAD;
        }
    }
    __syncthreads();
    U ca = bins[2 * t], cb = bins[2 * t + 1];
    U off = scan_block<B / 32>(ca + cb, w) - ca - cb;
    U s = slice(blockIdx.x);
    Pair prev = (ca | cb) ? atomicAdd(&m->counts[s][t], pack(ca, cb)) : 0;
    #pragma unroll
    for (U j = 0; j < 2; ++j) {
        U row = 2 * t + j, count = j ? cb : ca;
        start[row] = off;
        if (count) {
            U dst = part(prev, j);
            U loc = Layout(row, s, unit(n)).reserve(dst, count);
            origin[row] = loc == BAD ? BAD : loc + TILE - off;
        }
        off += count;
    }
    if (!t) {
        U count = bins[ROWS];
        U loc = count ? atomicAdd(&m->rest, count) : 0;
        origin[ROWS] = loc + count <= room(n) ? loc : BAD;
    }
    if (t == 1 && bins[ROWS + 1]) atomicAdd(&m->before, bins[ROWS + 1]);
    if (t == 2 && bins[ROWS + 2]) atomicAdd(&m->between, bins[ROWS + 2]);
    __syncthreads();
    #pragma unroll
    for (U i = 0; i < ITEMS / 2; ++i) {
        U lp = lows[i];
        #pragma unroll
        for (U j = 0; j < 2; ++j) {
            U tag = tags[2 * i + j], row = tag >> 16;
            if (row < ROWS) {
                U pos = start[row] + (tag & 65535u);
                staging[pos] = coarse_tag(tag, lp >> (16 * j));
            }
        }
    }
    U tail = bins[ROWS], sparse_base = origin[ROWS];
    if (sparse_base != BAD) {
        for (U p = t; p < tail; p += B) sparse[sparse_base + p] = staging[TILE - 1 - p];
    }
    __syncthreads();
    U central = w[31];
    #pragma unroll 4
    for (U i = 0; i < ITEMS; ++i) {
        U p = t + B * i;
        if (p < central) {
            U key = staging[p], dst = origin[key >> 16];
            if (dst != BAD) coarse[dst + p - TILE] = LowBits(key);
        }
    }
}

__global__ void join(Meta* m, U n) {
    __shared__ U w[B / 32];
    __shared__ U wc[B / 32];
    U t = threadIdx.x, a = 0, b = 0;
    U cap = Layout(2 * t, 0, unit(n)).capacity;
    bool over = false;
    #pragma unroll
    for (U s = 0; s < SLICES; ++s) {
        Pair value = m->counts[s][t];
        U x = part(value, 0), y = part(value, 1);
        a += x; b += y;
        over |= (x > cap || y > cap);
    }
    U end = scan_block<B / 32>(a + b, w);
    if (over || (!t && (m->rest > room(n) || w[31] + m->rest != n)))
        atomicExch(&m->invalid, 1u);
    if (2 * t + 2 == HALF) {
        m->neg = end;
        m->pos = w[31] - end;
    }
    U off = end - b + m->before + (2 * t >= HALF ? m->between : 0u);
    m->start[2 * t] = off - a;
    m->start[2 * t + 1] = off;
    m->row_count[2 * t] = a;
    m->row_count[2 * t + 1] = b;

    // Build exact compacted cold-row list (0 < count <= COLD_LIMIT)
    U ca = (a > 0u && a <= COLD_LIMIT) ? 1u : 0u;
    U cb = (b > 0u && b <= COLD_LIMIT) ? 1u : 0u;
    U cend = scan_block<B / 32>(ca + cb, wc);
    U coff = cend - ca - cb;
    if (ca) m->cold_rows[coff++] = static_cast<uint16_t>(2 * t);
    if (cb) m->cold_rows[coff] = static_cast<uint16_t>(2 * t + 1);
    if (t == 0u) m->cold_n = wc[31];
}

__device__ __forceinline__ void record4_fast(U hist_smem_base, U d) {
    U q = d >> 3;
    U inc = increment4(d);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("red.shared::cta.add.u32 [%0], %1;"
                 :: "r"(hist_smem_base + (q << 2)), "r"(inc) : "memory");
#else
    atomicAdd(reinterpret_cast<U*>(static_cast<uintptr_t>(hist_smem_base)) + q, inc);
#endif
}


__device__ __forceinline__ void store_f4_evict(float4* p, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)pol;
    asm volatile("st.global.wt.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    (void)pol;
    *p = v;
#endif
}

// Exact in-CTA carry repair: 8 segments x 8192 exact uint32 counters (32 KiB == HIST_BYTES).
__device__ __noinline__ void expand_exact_carry_repair(
    const LowBits* __restrict__ coarse, U n, const Meta* m, U row, float* __restrict__ y,
    U* exact, U* w
) {
    const U t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    U out_base = m->start[row];
    const U row_lo = lower(row);
    for (U seg = 0; seg < 8u; ++seg) {
        for (U i = t; i < 8192u; i += CT) exact[i] = 0u;
        __syncthreads();
        for (U s = 0; s < SLICES; ++s) {
            const LowBits* src = coarse + Layout(row, s, unit(n)).begin;
            U length = m->get(s, row);
            const uint4* src8 = reinterpret_cast<const uint4*>(src);
            const U len8 = length >> 3;
            auto bump = [&](U v) {
                if ((v >> 13) == seg) atomicAdd(exact + (v & 8191u), 1u);
            };
            for (U i = t; i < len8; i += CT) {
                uint4 q = src8[i];
                bump(q.x & 0xffffu); bump(q.x >> 16);
                bump(q.y & 0xffffu); bump(q.y >> 16);
                bump(q.z & 0xffffu); bump(q.z >> 16);
                bump(q.w & 0xffffu); bump(q.w >> 16);
            }
            const U p = (len8 << 3) + t;
            if (p < length) bump(src[p]);
        }
        __syncthreads();
        const U w_first = warp * 512u;
        U mine = 0u;
        for (U i = lane; i < 512u; i += 32u) mine += exact[w_first + i];
        scan_block<NW>(mine, w);
        U seg_total = w[NW - 1];
        if (seg_total) {
            U off = out_base + (warp ? w[warp - 1] : 0u);
            for (U r = 0; r < 16u; ++r) {
                U idx = w_first + r * 32u + lane;
                U cnt = exact[idx];
                U end = scan_warp(cnt, lane);
                U begin = end - cnt;
                U num = __shfl_sync(0xffffffffu, end, 31);
                if (cnt) {
                    float val = decode(row_lo + (seg << 13) + idx);
                    for (U k = 0; k < cnt; ++k) y[off + begin + k] = val;
                }
                off += num;
            }
            out_base += seg_total;
        }
        __syncthreads();
    }
}

// Hot-row 4-bit nibble histogram expand (handles strictly count > COLD_LIMIT)
__global__ void __launch_bounds__(512, 2) expand_hot4(
    const LowBits* __restrict__ coarse, U n, const Meta* __restrict__ m, float* __restrict__ y
) {
    if (m->invalid) return;
    const U row = work_row(blockIdx.x);
    const U count = m->row_count[row];
    if (count <= COLD_LIMIT) return;

    extern __shared__ U hist[];  // 32,768 B = 8,192 uint32s
    __shared__ U w[NW];
    __shared__ U cache[NW][STAGE / 4];
    const U t = threadIdx.x, lane = t & 31u, warp = t >> 5;

    for (U i = t; i < NW * WORDS; i += CT) hist[i] = 0u;
    __syncthreads();

    const U hist_smem_base = static_cast<U>(__cvta_generic_to_shared(hist));
    #pragma unroll 1
    for (U s = 0; s < SLICES; ++s) {
        const LowBits* src = coarse + Layout(row, s, unit(n)).begin;
        const U length = m->get(s, row);
        const uint4* src8 = reinterpret_cast<const uint4*>(src);
        const U len8 = length >> 3;
        for (U i = t; i < len8; i += CT) {
            uint4 q = src8[i];
            record4_fast(hist_smem_base, q.x & 0xffffu);
            record4_fast(hist_smem_base, q.x >> 16);
            record4_fast(hist_smem_base, q.y & 0xffffu);
            record4_fast(hist_smem_base, q.y >> 16);
            record4_fast(hist_smem_base, q.z & 0xffffu);
            record4_fast(hist_smem_base, q.z >> 16);
            record4_fast(hist_smem_base, q.w & 0xffffu);
            record4_fast(hist_smem_base, q.w >> 16);
        }
        const U p = (len8 << 3) + t;
        if (p < length) record4_fast(hist_smem_base, src[p]);
    }
    __syncthreads();

    const U first = warp * WORDS;
    U mine = 0u;
    #pragma unroll 4
    for (U i = lane; i < WORDS; i += 32u) mine += weight4(hist[first + i]);
    scan_block<NW>(mine, w);
    if (w[NW - 1] != count) {
        expand_exact_carry_repair(coarse, n, m, row, y, hist, w);
        return;
    }

    U off = m->start[row] + (warp ? w[warp - 1] : 0u);
    const U row_lo = lower(row);
    const U sign_mask = (row >= HALF) ? 0x80000000u : 0xffffffffu;
    const uint64_t evict_pol = mk_evict_first();
    #pragma unroll 1
    for (U i = 0; i < ROUNDS; ++i) {
        const U code = row_lo + (first + i * STRIPE) * FIELDS;
        const U base_raw = code ^ sign_mask;
        const U word = hist[first + i * STRIPE + lane];
        const U p0 = prefix4(word, 0u);
        const U p1 = prefix4(word, 1u);
        const U t0 = p0 >> 24;
        const U t1 = p1 >> 24;
        const U total = t0 + t1;
        const U end = scan_warp(total, lane), begin = end - total;
        const U num = __shfl_sync(0xffffffffu, end, 31);
        if (!num) continue;
        if (num <= STAGE - 3u) {
            const U bias = U(reinterpret_cast<uintptr_t>(y + off) >> 2);
            const Emit range(bias, num);
            auto* stage = reinterpret_cast<unsigned char*>(cache[warp]) + range.pad;
            const U lane8 = lane << 3;
            #pragma unroll 2
            for (U k = 0u; k < t0 || k < t1; ++k) {
                if (k < t0) stage[begin + k] = static_cast<unsigned char>(lane8 + which4(p0, k));
                if (k < t1) stage[begin + t0 + k] = static_cast<unsigned char>(lane8 + 4u + which4(p1, k));
            }
            __syncwarp();
            if (num < 32u) {
                for (U p = lane; p < num; p += 32u)
                    y[off + p] = __uint_as_float(base_raw ^ U(stage[p]));
            } else {
                if (lane < range.head + range.tail) {
                    U p = range.edge(lane);
                    y[off + p] = __uint_as_float(base_raw ^ U(stage[p]));
                }
                auto* dst = reinterpret_cast<float4*>(y + off + range.head);
                const U first4 = (range.pad + range.head) >> 2;
                for (U p = lane; p < range.full; p += 32u) {
                    U v = cache[warp][first4 + p];
                    store_f4_evict(dst + p, float4{
                        __uint_as_float(base_raw ^ (v & 255u)), __uint_as_float(base_raw ^ ((v >> 8) & 255u)),
                        __uint_as_float(base_raw ^ ((v >> 16) & 255u)), __uint_as_float(base_raw ^ (v >> 24))}, evict_pol);
                }
            }
            __syncwarp();
        } else {
            const U lane8 = lane << 3;
            for (U k = 0u; k < t0; ++k) y[off + begin + k] = decode(code + lane8 + which4(p0, k));
            for (U k = 0u; k < t1; ++k) y[off + begin + t0 + k] = decode(code + lane8 + 4u + which4(p1, k));
        }
        off += num;
    }
}

// Cold-row exact 16-bit CUB BlockRadixSort (handles strictly 0 < count <= COLD_LIMIT)
__global__ void __launch_bounds__(512, 2) expand_cold(
    const LowBits* __restrict__ coarse, U n, const Meta* __restrict__ m, float* __restrict__ y
) {
    if (m->invalid) return;
    using BlockSort = cub::BlockRadixSort<LowBits, 512, 16>;
    __shared__ typename BlockSort::TempStorage temp;

    const U row = static_cast<U>(m->cold_rows[blockIdx.x]);
    const U count = m->row_count[row];
    if (!count || count > COLD_LIMIT) return;

    const U t = threadIdx.x;
    LowBits keys[16];
    #pragma unroll
    for (U k = 0u; k < 16u; ++k) keys[k] = 0xffffu;

    // Load across the 4 slices into striped registers, then sort directly to striped order
    U slice_lens[SLICES];
    U slice_offs[SLICES];
    U acc = 0u;
    #pragma unroll
    for (U s = 0u; s < SLICES; ++s) {
        slice_offs[s] = acc;
        slice_lens[s] = m->get(s, row);
        acc += slice_lens[s];
    }
    const LowBits* sptrs[SLICES];
    #pragma unroll
    for (U s = 0u; s < SLICES; ++s) {
        sptrs[s] = coarse + Layout(row, s, unit(n)).begin;
    }

    #pragma unroll
    for (U k = 0u; k < 16u; ++k) {
        const U idx = t + 512u * k;
        if (idx < count) {
            LowBits val;
            if (idx < slice_offs[2]) {
                if (idx < slice_offs[1]) val = sptrs[0][idx];
                else val = sptrs[1][idx - slice_offs[1]];
            } else {
                if (idx < slice_offs[3]) val = sptrs[2][idx - slice_offs[2]];
                else val = sptrs[3][idx - slice_offs[3]];
            }
            keys[k] = val;
        }
    }

    BlockSort(temp).SortBlockedToStriped(keys);

    const U out_off = m->start[row];
    const U row_lo = lower(row);
    const uint64_t evict_pol = mk_evict_first();
    #pragma unroll
    for (U k = 0u; k < 16u; ++k) {
        const U idx = t + 512u * k;
        if (idx < count) {
            float val = decode(row_lo + static_cast<U>(keys[k]));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            (void)evict_pol;
            asm volatile("st.global.wt.f32 [%0], %1;"
                         :: "l"(y + out_off + idx), "f"(val) : "memory");
#else
            (void)evict_pol;
            y[out_off + idx] = val;
#endif
        }
    }
}

__global__ void write_sparse(const U* src, U count, U neg, U pos, float* y) {
    U i = blockIdx.x * B + threadIdx.x;
    if (i < count) {
        U key = src[i];
        y[place(key, i, neg, pos)] = decode(key);
    }
}

struct Scratch {
    void* main_ptr = nullptr;
    size_t main_cap = 0;
    void* cub_ptr = nullptr;
    size_t cub_cap = 0;
    U* h_status = nullptr;
    cudaEvent_t ev = nullptr;
    bool attr_set = false;
    int items_choice = 0;

    void* ensure_main(size_t bytes) {
        if (bytes > main_cap) {
            if (main_ptr) cudaFree(main_ptr);
            size_t alloc = ((bytes + (1ULL << 20) - 1) >> 20) << 20;
            C10_CUDA_CHECK(cudaMalloc(&main_ptr, alloc));
            main_cap = alloc;
        }
        return main_ptr;
    }
    void* ensure_cub(size_t bytes) {
        if (bytes > cub_cap) {
            if (cub_ptr) cudaFree(cub_ptr);
            size_t alloc = ((bytes + (1ULL << 20) - 1) >> 20) << 20;
            C10_CUDA_CHECK(cudaMalloc(&cub_ptr, alloc));
            cub_cap = alloc;
        }
        return cub_ptr;
    }
};
static Scratch g_sc[16];

template<typename K>
void radix(Scratch& sc, const K* x, K* y, int64_t n) {
    size_t bytes = 0;
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, bytes, x, y, n, 0, 32, 0));
    void* tmp = sc.ensure_cub(bytes);
    C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(tmp, bytes, x, y, n, 0, 32, 0));
}

} // namespace

void tag32_nibble_sort(torch::Tensor x, torch::Tensor y) {
    TORCH_CHECK(x.is_cuda() && x.device() == y.device() && x.is_contiguous() &&
                y.is_contiguous() && x.numel() == y.numel(), "contiguous CUDA tensors required");
    const c10::cuda::CUDAGuard guard(x.device());
    int dev = x.get_device();
    TORCH_CHECK(dev >= 0 && dev < 16, "device index out of range");
    Scratch& sc = g_sc[dev];
    int64_t size = x.numel();
    if (!size) return;
    const float* in = x.data_ptr<float>();
    float* out = y.data_ptr<float>();
    if (size == 1) {
        C10_CUDA_CHECK(cudaMemcpyAsync(out, in, sizeof(float), cudaMemcpyDeviceToDevice, 0));
        return;
    }
    auto props = at::cuda::getCurrentDeviceProperties();
    if (!sc.attr_set) {
        constexpr U static_group_smem = (ROWS * 3 + 5 + B / 32) * 4 + 2048;
        int optin = props->sharedMemPerBlockOptin;
        if (props->major >= 8 && optin >= int(B * 32 * 6 + static_group_smem)) {
            sc.items_choice = 32;
            C10_CUDA_CHECK(cudaFuncSetAttribute(group_keys<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, B * 32 * 6));
        } else if (props->major >= 8 && optin >= int(B * 20 * 6 + static_group_smem)) {
            sc.items_choice = 20;
            C10_CUDA_CHECK(cudaFuncSetAttribute(group_keys<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, B * 20 * 6));
        } else if (props->major >= 8 && optin >= int(B * 16 * 4 + static_group_smem)) {
            sc.items_choice = 16;
            C10_CUDA_CHECK(cudaFuncSetAttribute(group_keys_reglow<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, B * 16 * 4));
        } else if (props->major >= 8 && optin >= int(B * 8 * 6 + static_group_smem)) {
            sc.items_choice = 8;
            C10_CUDA_CHECK(cudaFuncSetAttribute(group_keys<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, B * 8 * 6));
        } else {
            sc.items_choice = 0;
        }
        if (sc.items_choice > 0) {
            C10_CUDA_CHECK(cudaFuncSetAttribute(expand_hot4, cudaFuncAttributeMaxDynamicSharedMemorySize, HIST_BYTES));
            C10_CUDA_CHECK(cudaHostAlloc(&sc.h_status, 32, cudaHostAllocDefault));
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&sc.ev, cudaEventDisableTiming));
            size_t cub_bytes = 0;
            C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
                nullptr, cub_bytes, static_cast<const U*>(nullptr), static_cast<U*>(nullptr),
                int64_t(room(1u << 27)), 0, 32, 0));
            sc.ensure_cub(cub_bytes);
        }
        sc.attr_set = true;
    }

    if (size < (1 << 25) || size > (1 << 27) || (reinterpret_cast<uintptr_t>(in) & 15u) || sc.items_choice == 0) {
        radix(sc, in, out, size);
        return;
    }

    U n = U(size);
    size_t bytes = sizeof(Meta) + size_t(storage(n)) * 2 + size_t(room(n)) * 4;
    void* buf = sc.ensure_main(bytes);
    Meta* m = static_cast<Meta*>(buf);
    LowBits* coarse = reinterpret_cast<LowBits*>(m + 1);
    U* sparse = reinterpret_cast<U*>(coarse + storage(n));
    C10_CUDA_CHECK(cudaMemsetAsync(m, 0, sizeof(Meta), 0));

    if (sc.items_choice == 32) {
        constexpr U TILE = B * 32;
        group_keys<32><<<(n + TILE - 1) / TILE, B, TILE * 6>>>(in, n, coarse, sparse, m);
    } else if (sc.items_choice == 20) {
        constexpr U TILE = B * 20;
        group_keys<20><<<(n + TILE - 1) / TILE, B, TILE * 6>>>(in, n, coarse, sparse, m);
    } else if (sc.items_choice == 16) {
        constexpr U TILE = B * 16;
        group_keys_reglow<16><<<(n + TILE - 1) / TILE, B, TILE * 4>>>(in, n, coarse, sparse, m);
    } else {
        constexpr U TILE = B * 8;
        group_keys<8><<<(n + TILE - 1) / TILE, B, TILE * 6>>>(in, n, coarse, sparse, m);
    }
    join<<<1, B>>>(m, n);
    // Async D2H copy of [rest, neg, pos, invalid, cold_n] (20 bytes) BEFORE expand_hot4 launches!
    C10_CUDA_CHECK(cudaMemcpyAsync(sc.h_status, m, 20, cudaMemcpyDeviceToHost, 0));
    C10_CUDA_CHECK(cudaEventRecord(sc.ev, 0));
    expand_hot4<<<ROWS, CT, HIST_BYTES>>>(coarse, n, m, out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    C10_CUDA_CHECK(cudaEventSynchronize(sc.ev));
    U rest = sc.h_status[0], neg = sc.h_status[1], pos = sc.h_status[2];
    U invalid = sc.h_status[3], cold_n = sc.h_status[4];
    if (invalid || !ok(n, rest, neg, pos)) {
        radix(sc, in, out, size);
        return;
    }
    if (cold_n) {
        expand_cold<<<cold_n, 512>>>(coarse, n, m, out);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (rest) {
        U* sorted = reinterpret_cast<U*>(coarse);
        radix(sc, sparse, sorted, rest);
        write_sparse<<<(rest + B - 1) / B, B>>>(sorted, rest, neg, pos, out);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}
"""

_mod = load_inline(
    name="pmpp_w11_06_sort_l4_cswt",
    cpp_sources="void tag32_nibble_sort(torch::Tensor x, torch::Tensor y);",
    cuda_sources=CUDA_SRC,
    functions=["tag32_nibble_sort"],
    extra_cuda_cflags=["-O3", "-I/usr/local/cuda/include/cccl"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    inp, out = data
    _mod.tag32_nibble_sort(inp, out)
    return out
