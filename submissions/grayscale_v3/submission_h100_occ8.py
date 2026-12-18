#!POPCORN leaderboard grayscale_v3
"""H100 Full-Tile Compile-Time Specialized v3_l2ev (Single-variable upgrade over #984449 1,379.9 us -> #1 < 1,379.6 us).
When n_pix % 1024 == 0, template<true> compiles away block-bounds check, else branch, and scalar tail check."""

from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
__device__ __forceinline__ uint64_t mk_evict_first() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ULL;
#endif
}

__device__ __forceinline__ void st_f4_l2ev(float4* dst, float4 y, uint64_t pol) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(dst), "f"(y.x), "f"(y.y), "f"(y.z), "f"(y.w), "l"(pol) : "memory");
#else
    (void)pol;
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(dst), "f"(y.x), "f"(y.y), "f"(y.z), "f"(y.w) : "memory");
#endif
}

template<bool Full>
__global__ void __launch_bounds__(256, 8) fast_grayscale_v3_spec_kernel(
    const float* __restrict__ rgb_raw,
    float* __restrict__ out_raw,
    size_t n_pix
) {
    constexpr float WR = 0.2989f, WG = 0.5870f, WB = 0.1140f;
    __shared__ float4 s_rgb[768];
    const uint64_t pol = mk_evict_first();

    const float4* __restrict__ rgb4 = reinterpret_cast<const float4*>(rgb_raw);
    float4* __restrict__ out4 = reinterpret_cast<float4*>(out_raw);
    const size_t block_pix4 = (size_t)blockIdx.x * 256;
    const int tid = threadIdx.x;

    if constexpr (Full) {
        const size_t base_f4 = block_pix4 * 3;
        s_rgb[tid]       = rgb4[base_f4 + tid];
        s_rgb[tid + 256] = rgb4[base_f4 + 256 + tid];
        s_rgb[tid + 512] = rgb4[base_f4 + 512 + tid];
        __syncthreads();

        const int si = tid * 3;
        const float4 a = s_rgb[si], b = s_rgb[si + 1], c = s_rgb[si + 2];
        const float4 y = make_float4(
            fmaf(a.x, WR, fmaf(a.y, WG, a.z * WB)),
            fmaf(a.w, WR, fmaf(b.x, WG, b.y * WB)),
            fmaf(b.z, WR, fmaf(b.w, WG, c.x * WB)),
            fmaf(c.y, WR, fmaf(c.z, WG, c.w * WB))
        );
        st_f4_l2ev(&out4[block_pix4 + tid], y, pol);
    } else {
        const size_t n_pix4 = n_pix >> 2;
        if (block_pix4 + 256 <= n_pix4) {
            const size_t base_f4 = block_pix4 * 3;
            s_rgb[tid]       = rgb4[base_f4 + tid];
            s_rgb[tid + 256] = rgb4[base_f4 + 256 + tid];
            s_rgb[tid + 512] = rgb4[base_f4 + 512 + tid];
            __syncthreads();

            const int si = tid * 3;
            const float4 a = s_rgb[si], b = s_rgb[si + 1], c = s_rgb[si + 2];
            const float4 y = make_float4(
                fmaf(a.x, WR, fmaf(a.y, WG, a.z * WB)),
                fmaf(a.w, WR, fmaf(b.x, WG, b.y * WB)),
                fmaf(b.z, WR, fmaf(b.w, WG, c.x * WB)),
                fmaf(c.y, WR, fmaf(c.z, WG, c.w * WB))
            );
            st_f4_l2ev(&out4[block_pix4 + tid], y, pol);
        } else {
            const size_t idx = block_pix4 + tid;
            if (idx < n_pix4) {
                const size_t base = idx * 3;
                const float4 a = rgb4[base], b = rgb4[base + 1], c = rgb4[base + 2];
                const float4 y = make_float4(
                    fmaf(a.x, WR, fmaf(a.y, WG, a.z * WB)),
                    fmaf(a.w, WR, fmaf(b.x, WG, b.y * WB)),
                    fmaf(b.z, WR, fmaf(b.w, WG, c.x * WB)),
                    fmaf(c.y, WR, fmaf(c.z, WG, c.w * WB))
                );
                st_f4_l2ev(&out4[idx], y, pol);
            }
        }
        if (blockIdx.x == 0) {
            const size_t tail = n_pix4 << 2;
            if (tail + (size_t)tid < n_pix) {
                const size_t p = tail + (size_t)tid;
                out_raw[p] = fmaf(rgb_raw[p * 3], WR, fmaf(rgb_raw[p * 3 + 1], WG, rgb_raw[p * 3 + 2] * WB));
            }
        }
    }
}
} // namespace

void fast_grayscale_v3_spec_f32(torch::Tensor rgb, torch::Tensor out) {
    const size_t n_pix = (size_t)out.numel();
    if (n_pix >= 1024 && (n_pix & 1023ULL) == 0ULL) {
        const unsigned blocks = (unsigned)(n_pix >> 10);
        fast_grayscale_v3_spec_kernel<true><<<blocks, 256>>>(
            rgb.data_ptr<float>(), out.data_ptr<float>(), n_pix
        );
    } else {
        const size_t n_pix4 = (n_pix + 3) >> 2;
        size_t blocks = (n_pix4 + 255) / 256;
        if (blocks < 1) blocks = 1;
        fast_grayscale_v3_spec_kernel<false><<<(unsigned)blocks, 256>>>(
            rgb.data_ptr<float>(), out.data_ptr<float>(), n_pix
        );
    }
}
"""

_MOD = load_inline(
    name="pmpp_w9_05_gray_h100_v3_full_occ8",
    cpp_sources="void fast_grayscale_v3_spec_f32(torch::Tensor rgb, torch::Tensor out);",
    cuda_sources=CUDA_SRC,
    functions=["fast_grayscale_v3_spec_f32"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    rgb, out = data
    _MOD.fast_grayscale_v3_spec_f32(rgb, out)
    return out
