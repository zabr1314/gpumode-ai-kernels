#!POPCORN leaderboard sort_v3
"""Hopper H100 Persistent 132-CTA 32K-Tile Sort v2 (Wave 9A Shot 1: SM90 contiguous nc+evict_first loads, L1::no_allocate stores, no runhead, uint4 shard loads & carry repair, merged memset).

Upgrades Wave 2 Persist16K (#986144, 761.2 us) based on exact CPU replay & race audit:
1. Doubles micro-tile 16K -> 32K (ITEMS=32, 4x Blackwell v8.b32 loads) with 8-granularity Poisson-matched
   CAP64[64] table (exact 108,544 uint16 slots = 217,088 B dynamic SMEM):
   - Halves micro-tiles (6,104 -> 3,052), slashes empty row checks 2.75x (7.25M -> 2.63M), lifts flush
     lane efficiency 41.7% -> 55.9%, and cuts SMEM remainder moves 192 MB -> 144 MB.
2. Adds exact 264 KiB overflow side buffer (`extra_count[2048]` + `extra[2048][64]`) so rare local micro-tile
   overflows (~5 keys across 100M N(0,1)) are captured cleanly without triggering CUB fallback.
3. Fixes P0-1 (`m->row_count[ROWS]` written in join, removing w[] reuse hazard) and P0-2 (zero-race
   ctrl_pub + `__syncthreads_or(local_err)` overlapping sparse global atomicAdd behind dense flush!).
4. Transposes `lengths[148][2048]` -> `lengthsT[2048][160]` via 32x32 SMEM tile so every Expand CTA
   preloads all 148 shard lengths into SMEM in ONE coalesced read.
5. Upgrades Expand to 4-bit packed nibbles (32 KiB SMEM, 16 rounds vs 22, zero div-by-6, `__popc` SIMD
   which4, exact 8x8192 carry repair) + Cold-Row `cub::BlockRadixSort<uint16_t, 512, 16>` split.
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
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace {
using U = uint32_t;
using LowBits = uint16_t;

constexpr U CTA = 132;
constexpr U PLANES = 5;
constexpr U CTA_PAD = 160;
constexpr U B = 1024, CT = 512, NW = CT / 32;
constexpr U ITEMS = 32, TILE = B * ITEMS;
constexpr U SPAN = 1u << 26, NEG = 0x3f800000u, POS = 0xbc800000u;
constexpr U SHIFT = 16, WIDTH = 1u << SHIFT, HALF = SPAN / WIDTH, ROWS = 2 * HALF;
constexpr U FIELDS = 8, BITS = 4, STRIPE = 32, STAGE = 1024;
constexpr U ROUND_KEYS = NW * STRIPE * FIELDS, ROUNDS = WIDTH / ROUND_KEYS;
constexpr U WORDS = ROUNDS * STRIPE, HIST_BYTES = WORDS * NW * sizeof(U);
constexpr U SPARSE_CAP = 1024;
constexpr U EXTRA_CAP = 64;
constexpr U COLD_LIMIT = 8192;
constexpr U SMEM_SLOTS = 108544;
constexpr U SMEM_DYN_BYTES = SMEM_SLOTS * sizeof(LowBits);
constexpr U BAD = 0xffffffffu;
static_assert(ROWS == 2048 && B == 1024 && ITEMS == 32 && TILE == 32768);
static_assert(ROUNDS == 16 && WORDS == 512 && HIST_BYTES == 32768 && HIST_BYTES == 8192 * sizeof(U));
static_assert(SMEM_DYN_BYTES == 217088);
static_assert(PLANES == (CTA + 31u) / 32u && CTA_PAD == PLANES * 32u);

__host__ __device__ inline U encode_u32(U u) {
    return u ^ ((0u - (u >> 31)) | 0x80000000u);
}
__device__ __forceinline__ U encode(float x) {
    return encode_u32(__float_as_uint(x));
}
__host__ __device__ inline U decode_u32(U key) {
    return key ^ (((key >> 31) - 1u) | 0x80000000u);
}
__device__ __forceinline__ float decode(U key) {
    return __uint_as_float(decode_u32(key));
}
__host__ __device__ inline U delta(U key) {
    return key - ((key >> 31) ? POS : NEG);
}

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
__host__ __device__ inline U work_row(U i) {
    U e = (0x01237456u >> ((i >> 8) * 4)) & 15;
    U j = e * 128 + ((i >> 1) & 127);
    return (i & 1) ? HALF + j : HALF - 1 - j;
}

// 8-granularity Poisson-matched SMEM capacity per 16-row group (exact 108,544 slots = 217,088 B)
constexpr uint16_t CAP64[64] = {
     24,  24,  24,  24,  24,  24,  24,  24,
     32,  32,  32,  32,  32,  32,  32,  32,
     40,  40,  40,  40,  40,  40,  40,  40,
     48,  48,  48,  48,  48,  48,  48,  48,
     72,  72,  72,  64,  64,  64,  64,  64,
     96,  96,  96,  88,  88,  88,  80,  80,
    120, 112,  96,  88,  80,  72,  64,  56,
     72,  56,  40,  32,  32,  24,  24,  24
};
static inline U row_smem_cap32k(U row) {
    U j = row < HALF ? (HALF - 1u - row) : (row - HALF);
    return static_cast<U>(CAP64[j >> 4]);
}

__constant__ uint16_t c_grp_base8[128];
__constant__ uint16_t c_grp_cap[128];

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

struct alignas(128) Meta {
    // First 20 bytes copied async to host pinned h_status[5]: rest, neg, pos, invalid, cold_n
    U rest, neg, pos, invalid, cold_n, before, between, unused1;
    U extra_count[ROWS];
    U start[ROWS];
    U row_count[ROWS];
    U row_base[ROWS];
    U row_stride[ROWS];
    uint16_t cold_rows[ROWS];
};

struct Float8 { float4 lo, hi; };

__device__ __forceinline__ uint64_t mk_evict_first_early() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ float4 load4_evict(const float4* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 v;
    asm("ld.global.L1::no_allocate.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol));
    return v;
#else
    (void)pol;
    return *p;
#endif
}

__device__ __forceinline__ void store_v8_b32(void* dst, uint4 lo, uint4 hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && CUDART_VERSION >= 12090
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(dst),
                    "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4* p = static_cast<uint4*>(dst);
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w) : "memory");
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p + 1), "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
#else
    uint4* p = static_cast<uint4*>(dst);
    p[0] = lo;
    p[1] = hi;
#endif
}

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

__device__ __forceinline__ void classify_direct32k(
    U key, U* cursor, LowBits* sm16, U* sparse_smem, U* ctrl,
    LowBits* __restrict__ extra, Meta* __restrict__ m
) {
    U row = group_of(key);
    if (row < ROWS) {
        U old = atomicAdd(cursor + row, 1u);
        U lo = old & 65535u;
        if (lo < 32768u) {
            U vec = (old >> 16) - 16u * ((32768u - lo + 7u) >> 3);
            sm16[8u * vec + (lo & 7u)] = static_cast<LowBits>(key);
        } else {
            U ei = atomicAdd(m->extra_count + row, 1u);
            if (ei < EXTRA_CAP) {
                extra[row * EXTRA_CAP + ei] = static_cast<LowBits>(key);
            } else {
                atomicExch(ctrl + 3, 1u);
            }
        }
    } else {
        U idx = atomicAdd(ctrl + 0, 1u);
        if (idx < SPARSE_CAP) {
            sparse_smem[idx] = key;
        } else {
            atomicExch(ctrl + 3, 1u);
        }
        if (key < POS) atomicAdd(ctrl + 1 + U(key >= NEG), 1u);
    }
}

__global__ void __launch_bounds__(1024, 1) group_keys_persist32k(
    const float* __restrict__ x,
    U n,
    LowBits* __restrict__ coarse,
    uint16_t* __restrict__ lengths,
    U* __restrict__ sparse,
    LowBits* __restrict__ extra,
    Meta* __restrict__ m
) {
    extern __shared__ __align__(16) LowBits sm16[];
    uint4* sm_u4 = reinterpret_cast<uint4*>(sm16);
    __shared__ U cursor[ROWS];
    __shared__ U sparse_smem[SPARSE_CAP];
    // ctrl: [0]=tile_sparse_cnt, [1]=cta_before, [2]=cta_between, [3]=tile_err
    // ctrl_pub: [0]=published_scnt, [1]=published_sloc
    __shared__ U ctrl[4];
    __shared__ U ctrl_pub[2];

    const U t = threadIdx.x;
    const U prod = blockIdx.x;
    const U num_tiles = (n + TILE - 1u) / TILE;

    const U row0 = t, row1 = t + B;
    const U gid0 = row0 >> 4, r0 = row0 & 15u;
    const U gid1 = row1 >> 4, r1 = row1 & 15u;
    const U base8_0 = c_grp_base8[gid0], cap0 = c_grp_cap[gid0];
    const U base8_1 = c_grp_base8[gid1], cap1 = c_grp_cap[gid1];
    const U end8_0 = base8_0 + (cap0 >> 3) * 16u + r0;
    const U end8_1 = base8_1 + (cap1 >> 3) * 16u + r1;
    const U stride0 = m->row_stride[row0], stride1 = m->row_stride[row1];
    LowBits* dst0 = coarse + m->row_base[row0] + prod * stride0;
    LowBits* dst1 = coarse + m->row_base[row1] + prod * stride1;

    U flushed0 = 0u, flushed1 = 0u;
    U rem0 = 0u, rem1 = 0u;

    cursor[row0] = (end8_0 << 16) | (32768u - cap0);
    cursor[row1] = (end8_1 << 16) | (32768u - cap1);
    if (t < 4u) ctrl[t] = 0u;
    const uint64_t evict_pol = mk_evict_first_early();
    __syncthreads();

    auto flush_row = [&](U row, U base8, U end8, U cap, U r_in_g,
                         LowBits* dst, U stride, U& flushed, U& rem) -> int {
        U lo = cursor[row] & 65535u;
        U raw_count = lo - (32768u - cap);
        U count = raw_count < cap ? raw_count : cap;
        U full = count >> 4;
        U new_rem = count & 15u;
        int err = 0;
        if (full) {
            if ((flushed + full) * 16u <= stride) {
                for (U s = 0u; s < full; ++s) {
                    uint4 a = sm_u4[base8 + (2u * s) * 16u + r_in_g];
                    uint4 b = sm_u4[base8 + (2u * s + 1u) * 16u + r_in_g];
                    store_v8_b32(dst + (flushed + s) * 16u, a, b);
                }
                flushed += full;
                if (new_rem) {
                    sm_u4[base8 + 0u * 16u + r_in_g] = sm_u4[base8 + (2u * full) * 16u + r_in_g];
                    if (new_rem > 8u) {
                        sm_u4[base8 + 1u * 16u + r_in_g] = sm_u4[base8 + (2u * full + 1u) * 16u + r_in_g];
                    }
                }
            } else {
                err = 1;
            }
        }
        rem = new_rem;
        cursor[row] = (end8 << 16) | (32768u - cap + new_rem);
        return err;
    };

    #pragma unroll 1
    for (U tile = prod; tile < num_tiles; tile += CTA) {
        const U base = tile * TILE;
        const U len = n - base;
        if (len >= TILE) {
            const float4* src = reinterpret_cast<const float4*>(x + base);
            #pragma unroll
            for (U q = 0u; q < 4u; ++q) {
                Float8 v{load4_evict(src + t + B * (2u * q), evict_pol),
                         load4_evict(src + t + B * (2u * q + 1u), evict_pol)};
                classify_direct32k(encode(v.lo.x), cursor, sm16, sparse_smem, ctrl, extra, m);
                classify_direct32k(encode(v.lo.y), cursor, sm16, sparse_smem, ctrl, extra, m);
                classify_direct32k(encode(v.lo.z), cursor, sm16, sparse_smem, ctrl, extra, m);
                classify_direct32k(encode(v.lo.w), cursor, sm16, sparse_smem, ctrl, extra, m);
                classify_direct32k(encode(v.hi.x), cursor, sm16, sparse_smem, ctrl, extra, m);
                classify_direct32k(encode(v.hi.y), cursor, sm16, sparse_smem, ctrl, extra, m);
                classify_direct32k(encode(v.hi.z), cursor, sm16, sparse_smem, ctrl, extra, m);
                classify_direct32k(encode(v.hi.w), cursor, sm16, sparse_smem, ctrl, extra, m);
            }
        } else {
            for (U p = t; p < len; p += B) {
                classify_direct32k(encode(x[base + p]), cursor, sm16, sparse_smem, ctrl, extra, m);
            }
        }
        __syncthreads();

        // P0-2 fix: overlap sparse global atomicAdd (t==0) with dense flush (all threads),
        // then reduce any error cleanly via __syncthreads_or!
        int local_err = (ctrl[3] != 0u) ? 1 : 0;
        if (t == 0u) {
            U scnt = ctrl[0];
            ctrl[0] = 0u;
            U loc = scnt ? atomicAdd(&m->rest, scnt) : 0u;
            ctrl_pub[0] = scnt;
            ctrl_pub[1] = loc;
            if (loc + scnt > room(n)) local_err = 1;
        }
        local_err |= flush_row(row0, base8_0, end8_0, cap0, r0, dst0, stride0, flushed0, rem0);
        local_err |= flush_row(row1, base8_1, end8_1, cap1, r1, dst1, stride1, flushed1, rem1);

        if (__syncthreads_or(local_err)) {
            lengths[prod * ROWS + row0] = 0u;
            lengths[prod * ROWS + row1] = 0u;
            if (t == 0u) atomicExch(&m->invalid, 1u);
            return;
        }

        U scnt = ctrl_pub[0];
        if (scnt && t < scnt) {
            sparse[ctrl_pub[1] + t] = sparse_smem[t];
        }
        __syncthreads();
    }

    auto flush_final = [&](U row, U base8, U r_in_g, LowBits* dst, U stride, U flushed, U rem) {
        U total_len = flushed * 16u + rem;
        if (rem) {
            if ((flushed + 1u) * 16u <= stride) {
                uint4 a = sm_u4[base8 + 0u * 16u + r_in_g];
                uint4 b = (rem > 8u) ? sm_u4[base8 + 1u * 16u + r_in_g] : make_uint4(0u, 0u, 0u, 0u);
                store_v8_b32(dst + flushed * 16u, a, b);
            } else {
                atomicExch(&m->invalid, 1u);
                total_len = 0u;
            }
        }
        lengths[prod * ROWS + row] = static_cast<uint16_t>(total_len);
    };

    flush_final(row0, base8_0, r0, dst0, stride0, flushed0, rem0);
    flush_final(row1, base8_1, r1, dst1, stride1, flushed1, rem1);

    if (t == 0u) {
        if (ctrl[1]) atomicAdd(&m->before, ctrl[1]);
        if (ctrl[2]) atomicAdd(&m->between, ctrl[2]);
    }
}

// 32x32 SMEM transpose + fused 5-plane row sum: lengths[148][2048] -> lengthsT[2048][160] + partial[5][2048]
__global__ void transpose_lengths(
    const uint16_t* __restrict__ src,
    uint16_t* __restrict__ dst,
    U* __restrict__ partial
) {
    __shared__ uint16_t tile[32][33];
    const U r0 = blockIdx.x * 32u;
    const U p0 = blockIdx.y * 32u;
    const U tx = threadIdx.x;  // 0..31
    const U ty = threadIdx.y;  // 0..7
    #pragma unroll
    for (U k = 0u; k < 32u; k += 8u) {
        U p = p0 + ty + k;
        U r = r0 + tx;
        tile[ty + k][tx] = (p < CTA && r < ROWS) ? src[p * ROWS + r] : uint16_t(0);
    }
    __syncthreads();
    #pragma unroll
    for (U k = 0u; k < 32u; k += 8u) {
        U r = r0 + ty + k;
        U p = p0 + tx;
        U v = (p < CTA && r < ROWS) ? static_cast<U>(tile[tx][ty + k]) : 0u;
        if (r < ROWS && p < CTA_PAD) {
            dst[r * CTA_PAD + p] = static_cast<uint16_t>(v);
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        U sum = __reduce_add_sync(0xffffffffu, v);
#else
        U sum = v;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
#endif
        if (tx == 0u && r < ROWS) {
            partial[blockIdx.y * ROWS + r] = sum;
        }
    }
}

__global__ void join_persist32k(const U* __restrict__ partial, Meta* __restrict__ m, U n) {
    __shared__ U w[B / 32];
    __shared__ U wc[B / 32];
    const U t = threadIdx.x;
    const U r0 = 2u * t, r1 = 2u * t + 1u;
    U a = m->extra_count[r0];
    U b = m->extra_count[r1];
    bool over = (a > EXTRA_CAP || b > EXTRA_CAP);
    #pragma unroll
    for (U pl = 0u; pl < PLANES; ++pl) {
        a += partial[pl * ROWS + r0];
        b += partial[pl * ROWS + r1];
    }
    U end = scan_block<B / 32>(a + b, w);
    if (over || (t == 0u && (m->rest > room(n) || w[31] + m->rest != n))) {
        atomicExch(&m->invalid, 1u);
    }
    if (2u * t + 2u == HALF) {
        m->neg = end;
        m->pos = w[31] - end;
    }
    U off = end - b + m->before + (2u * t >= HALF ? m->between : 0u);
    m->start[r0] = off - a;
    m->start[r1] = off;
    m->row_count[r0] = a;
    m->row_count[r1] = b;

    U ca = (a > 0u && a <= COLD_LIMIT) ? 1u : 0u;
    U cb = (b > 0u && b <= COLD_LIMIT) ? 1u : 0u;
    U cend = scan_block<B / 32>(ca + cb, wc);
    U coff = cend - ca - cb;
    if (ca) m->cold_rows[coff++] = static_cast<uint16_t>(r0);
    if (cb) m->cold_rows[coff] = static_cast<uint16_t>(r1);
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

__device__ __forceinline__ uint64_t mk_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void store_f4_evict(float4* p, float4 v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *p = v;
#endif
}

__device__ __noinline__ void expand_exact_carry_repair(
    const LowBits* __restrict__ coarse, const uint16_t* sm_len,
    const LowBits* __restrict__ extra, const Meta* m, U row, float* __restrict__ y,
    U* exact, U* w
) {
    const U t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const U row_base = m->row_base[row];
    const U row_stride = m->row_stride[row];
    const U ec = m->extra_count[row];
    U out_base = m->start[row];
    const U row_lo = lower(row);
    for (U seg = 0u; seg < 8u; ++seg) {
        for (U i = t; i < 8192u; i += CT) exact[i] = 0u;
        __syncthreads();
        for (U p = warp; p < CTA; p += NW) {
            U len = sm_len[p];
            if (!len) continue;
            const LowBits* src = coarse + row_base + p * row_stride;
            const uint4* src8 = reinterpret_cast<const uint4*>(src);
            const U len8 = len >> 3;
            auto bump = [&](U v) {
                if ((v >> 13) == seg) atomicAdd(exact + (v & 8191u), 1u);
            };
            for (U i = lane; i < len8; i += 32u) {
                uint4 q = src8[i];
                bump(q.x & 0xffffu); bump(q.x >> 16);
                bump(q.y & 0xffffu); bump(q.y >> 16);
                bump(q.z & 0xffffu); bump(q.z >> 16);
                bump(q.w & 0xffffu); bump(q.w >> 16);
            }
            const U tail = len8 << 3;
            if (tail + lane < len) bump(src[tail + lane]);
        }
        if (t < ec) {
            U v = extra[row * EXTRA_CAP + t];
            if ((v >> 13) == seg) atomicAdd(exact + (v & 8191u), 1u);
        }
        __syncthreads();
        const U w_first = warp * 512u;
        U mine = 0u;
        for (U i = lane; i < 512u; i += 32u) mine += exact[w_first + i];
        scan_block<NW>(mine, w);
        U seg_total = w[NW - 1];
        if (seg_total) {
            U off = out_base + (warp ? w[warp - 1] : 0u);
            for (U r = 0u; r < 16u; ++r) {
                U idx = w_first + r * 32u + lane;
                U cnt = exact[idx];
                U end = scan_warp(cnt, lane);
                U begin = end - cnt;
                U num = __shfl_sync(0xffffffffu, end, 31);
                if (cnt) {
                    float val = decode(row_lo + (seg << 13) + idx);
                    for (U k = 0u; k < cnt; ++k) y[off + begin + k] = val;
                }
                off += num;
            }
            out_base += seg_total;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(512, 3) expand_hot4_persist32k(
    const LowBits* __restrict__ coarse,
    const uint16_t* __restrict__ lengthsT,
    const LowBits* __restrict__ extra,
    const Meta* __restrict__ m,
    float* __restrict__ y
) {
    if (m->invalid) return;
    const U row = work_row(blockIdx.x);
    const U count = m->row_count[row];
    if (count <= COLD_LIMIT) return;

    extern __shared__ U hist[];  // 32,768 B
    __shared__ U w[NW];
    __shared__ uint16_t sm_len[CTA];
    __shared__ U cache[NW][STAGE / 4];

    const U t = threadIdx.x, lane = t & 31u, warp = t >> 5;
    const U row_base = m->row_base[row];
    const U row_stride = m->row_stride[row];
    const U ec = m->extra_count[row];

    // Coalesced preload of all 148 shard lengths into SMEM while zeroing hist!
    if (t < CTA) sm_len[t] = lengthsT[row * CTA_PAD + t];
    for (U i = t; i < NW * WORDS; i += CT) hist[i] = 0u;
    __syncthreads();

    const U hist_smem_base = static_cast<U>(__cvta_generic_to_shared(hist));
    #pragma unroll 1
    for (U p = warp; p < CTA; p += NW) {
        U len = sm_len[p];
        if (!len) continue;
        const LowBits* src = coarse + row_base + p * row_stride;
        const uint4* src8 = reinterpret_cast<const uint4*>(src);
        const U len8 = len >> 3;
        for (U i = lane; i < len8; i += 32u) {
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
        const U rem = len & 7u;
        if (rem && lane == 0u) {
            uint4 tv = src8[len8];
            record4_fast(hist_smem_base, tv.x & 0xffffu);
            if (rem > 1u) record4_fast(hist_smem_base, tv.x >> 16);
            if (rem > 2u) record4_fast(hist_smem_base, tv.y & 0xffffu);
            if (rem > 3u) record4_fast(hist_smem_base, tv.y >> 16);
            if (rem > 4u) record4_fast(hist_smem_base, tv.z & 0xffffu);
            if (rem > 5u) record4_fast(hist_smem_base, tv.z >> 16);
            if (rem > 6u) record4_fast(hist_smem_base, tv.w & 0xffffu);
        }
    }
    if (t < ec) {
        record4_fast(hist_smem_base, extra[row * EXTRA_CAP + t]);
    }
    __syncthreads();

    const U first = warp * WORDS;
    U mine = 0u;
    #pragma unroll 4
    for (U i = lane; i < WORDS; i += 32u) mine += weight4(hist[first + i]);
    scan_block<NW>(mine, w);
    if (w[NW - 1] != count) {
        expand_exact_carry_repair(coarse, sm_len, extra, m, row, y, hist, w);
        return;
    }

    U off = m->start[row] + (warp ? w[warp - 1] : 0u);
    const U row_lo = lower(row);
    const uint64_t evict_pol = mk_evict_first();
    #pragma unroll 1
    for (U i = 0u; i < ROUNDS; ++i) {
        const U code = row_lo + (first + i * STRIPE) * FIELDS;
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
                    y[off + p] = decode(code + U(stage[p]));
            } else {
                if (lane < range.head + range.tail) {
                    U p = range.edge(lane);
                    y[off + p] = decode(code + U(stage[p]));
                }
                auto* dst = reinterpret_cast<float4*>(y + off + range.head);
                const U first4 = (range.pad + range.head) >> 2;
                for (U p = lane; p < range.full; p += 32u) {
                    U v = cache[warp][first4 + p];
                    store_f4_evict(dst + p, float4{
                        decode(code + (v & 255u)), decode(code + ((v >> 8) & 255u)),
                        decode(code + ((v >> 16) & 255u)), decode(code + (v >> 24))}, evict_pol);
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

__global__ void __launch_bounds__(512, 2) expand_cold_persist32k(
    const LowBits* __restrict__ coarse,
    const uint16_t* __restrict__ lengthsT,
    const LowBits* __restrict__ extra,
    const Meta* __restrict__ m,
    float* __restrict__ y
) {
    if (m->invalid) return;
    using BlockSort = cub::BlockRadixSort<LowBits, 512, 16>;
    __shared__ union {
        typename BlockSort::TempStorage sort_tmp;
        struct {
            uint16_t sm_len[CTA];
            uint16_t sm_off[CTA + 1];
            LowBits flat[COLD_LIMIT];
        } gather;
    } sm;

    const U row = static_cast<U>(m->cold_rows[blockIdx.x]);
    const U count = m->row_count[row];
    if (!count || count > COLD_LIMIT) return;

    const U t = threadIdx.x, warp = t >> 5, lane = t & 31u;
    const U row_base = m->row_base[row];
    const U row_stride = m->row_stride[row];
    const U ec = m->extra_count[row];

    __shared__ U w_cold[NW];
    U my_len = 0u;
    if (t < CTA) {
        my_len = lengthsT[row * CTA_PAD + t];
        sm.gather.sm_len[t] = static_cast<uint16_t>(my_len);
    }
    U my_end = scan_block<NW>(my_len, w_cold);
    if (t < CTA) sm.gather.sm_off[t] = static_cast<uint16_t>(my_end - my_len);
    if (t == 0u) sm.gather.sm_off[CTA] = static_cast<uint16_t>(w_cold[NW - 1]);
    __syncthreads();

    // Gather all 148 shards + extra into flat SMEM array (16 KiB), then load into registers
    for (U p = warp; p < CTA; p += NW) {
        U len = sm.gather.sm_len[p];
        if (!len) continue;
        U dst_off = sm.gather.sm_off[p];
        const LowBits* src = coarse + row_base + p * row_stride;
        for (U i = lane; i < len; i += 32u) {
            sm.gather.flat[dst_off + i] = src[i];
        }
    }
    if (t < ec) {
        sm.gather.flat[sm.gather.sm_off[CTA] + t] = extra[row * EXTRA_CAP + t];
    }
    __syncthreads();

    LowBits keys[16];
    #pragma unroll
    for (U k = 0u; k < 16u; ++k) {
        U idx = t + 512u * k;
        keys[k] = (idx < count) ? sm.gather.flat[idx] : LowBits(0xffffu);
    }
    __syncthreads();

    BlockSort(sm.sort_tmp).SortBlockedToStriped(keys);

    const U out_off = m->start[row];
    const U row_lo = lower(row);
    #pragma unroll
    for (U k = 0u; k < 16u; ++k) {
        U idx = t + 512u * k;
        if (idx < count) y[out_off + idx] = decode(row_lo + static_cast<U>(keys[k]));
    }
}

__global__ void write_sparse(const U* src, U count, U neg, U pos, float* y) {
    U i = blockIdx.x * B + threadIdx.x;
    if (i < count) {
        U key = src[i];
        y[place(key, i, neg, pos)] = decode(key);
    }
}

static inline double norm_cdf(double x) {
    return 0.5 * std::erfc(-x * 0.70710678118654752440);
}

struct Scratch {
    void* main_ptr = nullptr;
    size_t main_cap = 0;
    void* cub_ptr = nullptr;
    size_t cub_cap = 0;
    U* h_status = nullptr;
    cudaEvent_t ev = nullptr;
    bool attr_set = false;
    bool persist_ok = false;
    U cached_n = 0;
    U cached_coarse_u16 = 0;
    U h_row_base[ROWS];
    U h_row_stride[ROWS];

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
    void build_layout(U n) {
        if (cached_n == n) return;
        const U num_tiles = (n + TILE - 1u) / TILE;
        const U max_tiles = (num_tiles + CTA - 1u) / CTA;
        const double scale = double(max_tiles) * double(TILE);
        uint64_t off = 0;
        for (U r = 0u; r < ROWS; ++r) {
            U lo_k = lower(r);
            U hi_k = lo_k + WIDTH;
            float f0, f1;
            U u0 = decode_u32(lo_k), u1 = decode_u32(hi_k - 1u);
            std::memcpy(&f0, &u0, 4);
            std::memcpy(&f1, &u1, 4);
            double p_r = std::fabs(norm_cdf(double(f1)) - norm_cdf(double(f0)));
            double mu = scale * p_r;
            U st = static_cast<U>(std::ceil(mu + 9.0 * std::sqrt(mu) + 32.0));
            st = (st + 15u) & ~15u;
            if (st < 48u) st = 48u;
            if (st > 65520u) st = 65520u;
            h_row_base[r] = static_cast<U>(off);
            h_row_stride[r] = st;
            off += uint64_t(CTA) * uint64_t(st);
        }
        cached_coarse_u16 = static_cast<U>(off);
        cached_n = n;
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

void persist32k_sort(torch::Tensor x, torch::Tensor y) {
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
        constexpr U static_smem = ROWS * 4 + SPARSE_CAP * 4 + 256;
        int optin = props->sharedMemPerBlockOptin;
        if (props->major == 9 && optin >= int(SMEM_DYN_BYTES + static_smem)) {
            uint16_t h_base8[128], h_cap[128];
            U acc8 = 0;
            for (U g = 0; g < 128; ++g) {
                U cap = row_smem_cap32k(g * 16u);
                h_base8[g] = static_cast<uint16_t>(acc8);
                h_cap[g] = static_cast<uint16_t>(cap);
                acc8 += (cap >> 3) * 16u;
            }
            TORCH_CHECK(acc8 * 8u == SMEM_SLOTS, "SMEM layout mismatch");
            C10_CUDA_CHECK(cudaMemcpyToSymbol(c_grp_base8, h_base8, sizeof(h_base8)));
            C10_CUDA_CHECK(cudaMemcpyToSymbol(c_grp_cap, h_cap, sizeof(h_cap)));
            C10_CUDA_CHECK(cudaFuncSetAttribute(group_keys_persist32k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_DYN_BYTES));
            C10_CUDA_CHECK(cudaFuncSetAttribute(expand_hot4_persist32k, cudaFuncAttributeMaxDynamicSharedMemorySize, HIST_BYTES));
            C10_CUDA_CHECK(cudaHostAlloc(&sc.h_status, 32, cudaHostAllocDefault));
            C10_CUDA_CHECK(cudaEventCreateWithFlags(&sc.ev, cudaEventDisableTiming));
            size_t cub_bytes = 0;
            C10_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(
                nullptr, cub_bytes, static_cast<const U*>(nullptr), static_cast<U*>(nullptr),
                int64_t(room(1u << 27)), 0, 32, 0));
            sc.ensure_cub(cub_bytes);
            sc.persist_ok = true;
        }
        sc.attr_set = true;
    }

    if (size < (1 << 25) || size > (1 << 27) || (reinterpret_cast<uintptr_t>(in) & 15u) || !sc.persist_ok) {
        radix(sc, in, out, size);
        return;
    }

    U n = U(size);
    bool need_upload = (sc.cached_n != n);
    sc.build_layout(n);

    const size_t meta_bytes = ((sizeof(Meta) + 255) & ~size_t(255));
    const size_t len_bytes = ((size_t(CTA) * ROWS * sizeof(uint16_t) + 255) & ~size_t(255));
    const size_t lenT_bytes = ((size_t(ROWS) * CTA_PAD * sizeof(uint16_t) + 255) & ~size_t(255));
    const size_t part_bytes = ((size_t(PLANES) * ROWS * sizeof(U) + 255) & ~size_t(255));
    const size_t extra_bytes = ((size_t(ROWS) * EXTRA_CAP * sizeof(LowBits) + 255) & ~size_t(255));
    const size_t coarse_bytes = ((size_t(sc.cached_coarse_u16) * sizeof(LowBits) + 255) & ~size_t(255));
    const size_t sparse_bytes = size_t(room(n)) * sizeof(U);
    void* buf = sc.ensure_main(meta_bytes + len_bytes + lenT_bytes + part_bytes + extra_bytes + coarse_bytes + sparse_bytes);
    char* bp = static_cast<char*>(buf);
    Meta* m = reinterpret_cast<Meta*>(bp); bp += meta_bytes;
    uint16_t* lengths = reinterpret_cast<uint16_t*>(bp); bp += len_bytes;
    uint16_t* lengthsT = reinterpret_cast<uint16_t*>(bp); bp += lenT_bytes;
    U* partial = reinterpret_cast<U*>(bp); bp += part_bytes;
    LowBits* extra = reinterpret_cast<LowBits*>(bp); bp += extra_bytes;
    LowBits* coarse = reinterpret_cast<LowBits*>(bp); bp += coarse_bytes;
    U* sparse = reinterpret_cast<U*>(bp);

    // Single memset for contiguous control header (32B) + extra_count[ROWS] (8 KiB)
    C10_CUDA_CHECK(cudaMemsetAsync(m, 0, offsetof(Meta, start), 0));
    if (need_upload) {
        C10_CUDA_CHECK(cudaMemcpyAsync(m->row_base, sc.h_row_base, sizeof(sc.h_row_base), cudaMemcpyHostToDevice, 0));
        C10_CUDA_CHECK(cudaMemcpyAsync(m->row_stride, sc.h_row_stride, sizeof(sc.h_row_stride), cudaMemcpyHostToDevice, 0));
    }

    group_keys_persist32k<<<CTA, B, SMEM_DYN_BYTES>>>(in, n, coarse, lengths, sparse, extra, m);
    transpose_lengths<<<dim3(ROWS / 32, (CTA + 31) / 32), dim3(32, 8)>>>(lengths, lengthsT, partial);
    join_persist32k<<<1, B>>>(partial, m, n);
    C10_CUDA_CHECK(cudaMemcpyAsync(sc.h_status, m, 20, cudaMemcpyDeviceToHost, 0));
    C10_CUDA_CHECK(cudaEventRecord(sc.ev, 0));
    expand_hot4_persist32k<<<ROWS, CT, HIST_BYTES>>>(coarse, lengthsT, extra, m, out);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    C10_CUDA_CHECK(cudaEventSynchronize(sc.ev));
    U rest = sc.h_status[0], neg = sc.h_status[1], pos = sc.h_status[2];
    U invalid = sc.h_status[3], cold_n = sc.h_status[4];
    if (invalid || !ok(n, rest, neg, pos)) {
        radix(sc, in, out, size);
        return;
    }
    if (cold_n) {
        expand_cold_persist32k<<<cold_n, 512>>>(coarse, lengthsT, extra, m, out);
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
    name="pmpp_w9_01_sort_h100_p32k_v2",
    cpp_sources="void persist32k_sort(torch::Tensor x, torch::Tensor y);",
    cuda_sources=CUDA_SRC,
    functions=["persist32k_sort"],
    extra_cuda_cflags=["-O3", "-I/usr/local/cuda/include/cccl"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    inp, out = data
    _mod.persist32k_sort(inp, out)
    return out
