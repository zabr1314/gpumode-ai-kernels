#!POPCORN leaderboard vectoradd_v3
"""H100 FP16 VectorAdd Wave 19A (#58): Exact single-variable store swap of w18_12 (ef -> cs).

Wave 18B w18_05 measured v4 1024x1 pl+cs = 524.15 us (524.02/524.28) vs pl+ef = 524.13 us.
Live w18_12 (pl+ef) scored 529.640 pub / 529.280 sec.
This isolated ranked experiment swaps only the vector store from L1::no_allocate L2::evict_first
to st.global.cs.v4.u32; if it also lands ~529 us, H100 VectorAdd is retired for Wave 19.
Default queue only.
"""
from __future__ import annotations

import torch
from torch.utils.cpp_extension import load_inline
from task import input_t, output_t

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using U32 = unsigned;

__device__ __forceinline__ U32 plus2(U32 a, U32 b) {
    U32 c;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));
    return c;
}

__device__ __forceinline__ uint4 plus8(uint4 a, uint4 b) {
    return make_uint4(plus2(a.x, b.x), plus2(a.y, b.y), plus2(a.z, b.z), plus2(a.w, b.w));
}

__device__ __forceinline__ void stu4_cs(uint4* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    *p = v;
#endif
}

__global__ void __launch_bounds__(1024, 2)
k_vadd_h100_1024_plcs(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ c) {
    const U32 idx = blockIdx.x * 1024u + threadIdx.x;
    stu4_cs(c + idx, plus8(a[idx], b[idx]));
}
} // namespace

torch::Tensor vadd_h100_1024_plcs(torch::Tensor A, torch::Tensor B, torch::Tensor C) {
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
            const U32 n8 = U32(n >> 3);
            k_vadd_h100_1024_plcs<<<n8 >> 10, 1024>>>(pa, pb, pc);
            return C;
        }
    }
    return torch::add_out(C, A, B);
}
"""

_MOD = load_inline(
    name="pmpp_w19_58_vadd_h100_1024_plcs",
    cpp_sources="torch::Tensor vadd_h100_1024_plcs(torch::Tensor A, torch::Tensor B, torch::Tensor C);",
    cuda_sources=CUDA_SRC,
    functions=["vadd_h100_1024_plcs"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def custom_kernel(data: input_t) -> output_t:
    return _MOD.vadd_h100_1024_plcs(data[0], data[1], data[2])
