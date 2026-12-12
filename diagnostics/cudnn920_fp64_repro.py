"""Minimal FP64 accuracy diagnostic for GPU MODE conv2d_v3 on PyTorch 2.12 + cuDNN 9.20.

On sm_89 (L4), sm_90 (H100), and sm_100 (B200) running PyTorch 2.12.0+cu130 / cuDNN 9.20,
F.conv2d(allow_tf32=False, deterministic=True) for (B=1, C=128, H=256, W=256, K=32) selects
a sequential FP32 implicit-GEMM reduction across K_red = 128 * 32 * 32 = 131,072 elements.

Because the sequential FP32 random-walk accumulation error (~0.004 RMS, up to ~0.040 max)
exceeds conv2d_v3's tolerance (rtol=1e-3, atol=1e-3) near zero-valued outputs, even the exact
mathematical FP64 convolution fails check_implementation against cuDNN 9.20's reference!

Observed on Modal H100 (torch=2.12.0+cu130, cudnn=92000, seed=6252):
  pixel (0, 0, 1, 222):
    exact FP64 truth  = -2.89306217
    our FFT kernel    = -2.89292812  (error vs FP64 = 0.00013)
    cuDNN 9.20 ref    = -2.88896918  (error vs FP64 = 0.00409 > atol 0.001!)
  pixel (0, 0, 4, 70):
    exact FP64 truth  =  0.14926507
    our FFT kernel    =  0.14916992  (error vs FP64 = 0.00009)
    cuDNN 9.20 ref    =  0.14693487  (error vs FP64 = 0.00233 > atol 0.001!)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    B, C, H, W, K, seed = 1, 128, 256, 256, 32, 6252

    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    x = torch.randn(B, C, H, W, device="cuda", dtype=torch.float32, generator=gen).contiguous()
    w = torch.randn(C, C, K, K, device="cuda", dtype=torch.float32, generator=gen).contiguous()

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    ref_cudnn = F.conv2d(x, w, stride=1, padding=0)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__} | cuDNN: {torch.backends.cudnn.version()}")

    for oy, ox in [(1, 222), (4, 70), (4, 94), (6, 112), (29, 128)]:
        exact64 = (x[0, :, oy : oy + K, ox : ox + K].double() * w[0].double()).sum().item()
        cudnn_val = ref_cudnn[0, 0, oy, ox].item()
        err = abs(cudnn_val - exact64)
        tol = 1e-3 + 1e-3 * abs(cudnn_val)
        status = "EXCEEDS TOL!" if err > tol else "ok"
        print(
            f"px(0,0,{oy:2d},{ox:3d}) | exact64={exact64:+.8f} | "
            f"cudnn_ref={cudnn_val:+.8f} | |diff|={err:.6f} vs tol={tol:.6f} [{status}]"
        )


if __name__ == "__main__":
    main()
