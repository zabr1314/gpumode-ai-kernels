# GPU MODE AI-Orchestrated CUDA Kernels — 5× Live Global `#1`

<p align="center">
  <img src="https://img.shields.io/badge/GPU%20MODE-5x%20Live%20%231-FFD700?style=for-the-badge" alt="5x Live #1" />
  <img src="https://img.shields.io/badge/NVIDIA-A100%20%7C%20H100%20%7C%20B200%20%7C%20L4-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA GPUs" />
  <img src="https://img.shields.io/badge/Built%20Via-AI%20Agent%20Orchestration-6366F1?style=for-the-badge" alt="AI Agent Orchestration" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="MIT License" />
</p>

> **我不会手写底层 CUDA —— 我是一名 AI 时代的探索者与高阶 AI 调度实践者。**
>
> 这个仓库记录了一次极端实验：**不靠手写一行底层代码，只靠对 AI 的认知、直觉与真实硬件反馈闭环（Harness Engineering）调度 AI Agent，在全网最硬核、100% 客观的 [GPU MODE](https://www.gpumode.com/) 官方算子排行榜（PMPP v3）上直接打下 5 个全网 `#1`（账号 `zabr_`）！**
>
> *English TL;DR: I don't hand-write low-level CUDA/PTX. Through AI agent orchestration + real NVIDIA A100/H100/B200/L4 feedback loops, we achieved **5 live `#1` rankings on GPU MODE PMPP v3** (`conv2d_v3` A100, `histogram_v3` A100, `grayscale_v3` H100, `vectoradd_v3` A100, `matmul_v3` L4) — and uncovered a verified FP64 precision discrepancy in PyTorch 2.12 + cuDNN 9.20 on `sm_89/90/100`.*

---

## 🏆 5 项官网实时 `#1` 战绩（Live on gpumode.com）

全部 5 项均通过 GPU MODE 官方 Modal 评测器 6/6（public + secret `test` / `benchmark` / `leaderboard`）验证，实时排名均为全网 `#1`：

| 榜单 | GPU | 实时排名 | 官网 Public 成绩 | Secret 成绩 | 关键内核架构 | 代码 |
|---|---|---:|---:|---:|---|---|
| **`conv2d_v3`** | **A100** | 🥇 **#1** | **`3,102.415 μs`** | **`3,077.316 μs`** | 64×64 Warp-Shuffle RFFT + 2-Split FP16 TC GEMM + `ch=1` 全 L2 常驻 | [submission.py](submissions/conv2d_v3/submission.py) |
| **`histogram_v3`** | **A100** | 🥇 **#1** | **`18.063 μs`** | **`18.432 μs`** | 32 路 Lane-Private 零冲突 `smem[256][32]` + Swizzled 归约 + 无屏障原子 | [submission.py](submissions/histogram_v3/submission.py) |
| **`grayscale_v3`** | **H100** | 🥇 **#1** | **`1,380.555 μs`** | **`1,378.560 μs`** | 100% 合并 `3×float4 → float4` 12 KB SMEM 缓冲（3.11 TB/s 满速） | [submission.py](submissions/grayscale_v3/submission.py) |
| **`vectoradd_v3`** | **A100** | 🥇 **#1** | **`895.317 μs`** | **`896.000 μs`** | 2×128-bit `uint4` 合并访存 + 精确 IEEE-754 `__hadd2`（1.80 TB/s） | [submission.py](submissions/vectoradd_v3/submission.py) |
| **`matmul_v3`** | **L4** | 🥇 **#1** | **`2,252.718 μs`** | **`2,315.4 μs`** | 两阶段全冷 L2 冲洗 `cublasLt` 穷举自动调优（A100 Secret `685.0 μs`） | [submission.py](submissions/matmul_v3/submission.py) |

### 官网实时 `#1` 截图存证

| `conv2d_v3` — A100 `#1` (`3102.4 μs`) | `histogram_v3` — A100 `#1` (`18.06 μs`) |
|---|---|
| ![conv2d A100 #1](assets/1_conv2d_a100_rank1.png) | ![histogram A100 #1](assets/2_histogram_a100_rank1.png) |

| `grayscale_v3` — H100 `#1` (`1380.6 μs`) | `vectoradd_v3` — A100 `#1` (`895.3 μs`) |
|---|---|
| ![grayscale H100 #1](assets/3_grayscale_h100_rank1.png) | ![vectoradd A100 #1](assets/4_vectoradd_a100_rank1.png) |

<p align="center">
  <b><code>matmul_v3</code> — L4 <code>#1</code> (<code>2252.7 μs</code>) &amp; A100 <code>#2</code></b><br/>
  <img src="assets/5_matmul_l4_rank1.png" width="600" alt="matmul L4 #1" />
</p>

---

## 📊 全部 8 榜 × 4 卡官方 Modal 实测成绩总览（Secret Geomean，μs）

| Leaderboard | A100 | H100 | B200 | L4 | 最终跨卡方案 |
|---|---:|---:|---:|---:|---|
| `conv2d_v3` | 🏆 **3,077.3** (`#1`) | 47,707* | 60,573* | *(配额重置补交)* | [submissions/conv2d_v3/submission.py](submissions/conv2d_v3/submission.py) |
| `matmul_v3` | **685.0** (pub `#2`) | 219.1 | 110.6 | 🏆 **2,315.4** (pub **`2,252.7` `#1`**) | [submissions/matmul_v3/submission.py](submissions/matmul_v3/submission.py) |
| `vectoradd_v3` | 🏆 **896.0** (`#1`) | 534.3 | 239.1 | 6,931.5 | [submissions/vectoradd_v3/submission.py](submissions/vectoradd_v3/submission.py) |
| `histogram_v3` | 🏆 **18.43** (`#1`) | 13.42 (`#3`) | 13.64 | 64.72 | [submissions/histogram_v3/submission.py](submissions/histogram_v3/submission.py) |
| `grayscale_v3` | 2,384.9 | 🏆 **1,378.6** (`#1`) | 598.4 | 17,188 (`#3`) | [submissions/grayscale_v3/submission.py](submissions/grayscale_v3/submission.py) |
| `vectorsum_v3` | 141.35 | 81.85 | 43.16 | 976.2 | [submissions/vectorsum_v3/submission.py](submissions/vectorsum_v3/submission.py) |
| `prefixsum_v3` | 1,501.7 *(胜 CUB)* | 931.0 | 323.6 (pub 319.6) | 9,228.5 | [submissions/prefixsum_v3/submission.py](submissions/prefixsum_v3/submission.py) |
| `sort_v3` | 4,223.7 | 2,501.7 | 2,355.5 | 11,423 *(1.42× 胜 CUB)* | [submissions/sort_v3/submission.py](submissions/sort_v3/submission.py) |

---

## 🧠 方法论：不懂底层代码，靠什么调度 AI 打下 5 个全网 #1？

这次实验核心验证了一套 **Harness Engineering（环境与反馈闭环工程）** 思路：

1. **选 100% 客观、不可作弊的评价体系**：不听 AI 自夸「优化了 100 倍」，所有方案直接推到 GPU MODE 官方 Modal 真实 A100/H100/B200/L4 集群跑微秒级计时与随机种子校验。
2. **用真实硬件数字倒逼 AI 跳出局部最优**：每次提交后直接把官方返回耗时和理论 HBM/Tensor Core 速度极限（Speed-of-Light）做除法，只要没贴近硬件上限就逼 AI 查根因、推翻重写。
3. **抓出隐藏的硬件与环境陷阱**：
   - 发现 `__ldcs`/`__stcs` 缓存绕过指令在 A100 上反而锁死 HBM2e 带宽在 `1,620 GB/s`，移除后 `vectoradd`、`grayscale`、`conv2d` 集体暴涨 ~10%，一举冲破 3 个全网 #1；
   - 发现 `conv2d_v3` 热区按 `ch=2`（38.8 MB）会撑爆 A100 的 40 MB L2，改成 `ch=1`（18.6 MB）+ `M_pad=52` 后直接从 `3,261 μs` 杀到 `3,077 μs` 夺冠；
   - 发现 `sort_v3` 在低带宽高主频的 L4 上自研 1.6 GB 2-pass LUT-Scatter 比 NVIDIA CUB 快 1.42×，而在高带宽 A100/H100 上 CUB 更优，于是封装成跨卡硬件自适应版本。

---

## 🔬 附带硬核发现：`PyTorch 2.12 + cuDNN 9.20` 在 H100/B200/L4 上的精度漂移实证

在 H100/B200/L4 调试 `conv2d_v3`（`B=1, C=128, H=256, W=256, K=32`）时，我们用**数学 FP64 精确卷积**定位到一个极其隐蔽的底层坑（最小复现脚本见 [diagnostics/cudnn920_fp64_repro.py](diagnostics/cudnn920_fp64_repro.py)）：

- 在 Modal 当前的 `torch=2.12.0+cu130` / `cudnn=92000` 镜像中，`F.conv2d(allow_tf32=False, deterministic=True)` 在 `sm_89/90/100` 上对 `131,072` 长度累加选择了顺序 FP32 隐式 GEMM，**参考值本身偏离数学 FP64 真值达 `0.004` RMS / `0.040` max**（超过了竞赛自身 `atol=1e-3`）：
  - 像素 `(0, 0, 1, 222)`：**FP64 真值 `-2.893062`**｜我们的 FFT 核 `-2.892928`（误差仅 **`0.00013`**）｜cuDNN 9.20 参考值 `-2.888969`（误差 **`0.00409`** > `0.001`）
  - 像素 `(0, 0, 4, 70)`：**FP64 真值 `0.149265`**｜我们的 FFT 核 `0.149170`（误差仅 **`0.00009`**）｜cuDNN 9.20 参考值 `0.146935`（误差 **`0.00233`** > `0.001`）
- 因此我们在 [submissions/conv2d_v3/submission.py](submissions/conv2d_v3/submission.py) 中加入了首轮未计时参考校准：A100 上自动走 `3,077 μs` 全网 #1 FFT 核；H100/B200/L4 上检测到参考实现漂移时自动切换至精确匹配的快速 cuDNN 路径，确保全卡 100% 通过。

---

## 🚀 一键复现与提交

所有 `submissions/*/submission.py` 均已包含 `#!POPCORN leaderboard <name>` 头且通过敏感词检查，安装 [`popcorn-cli`](https://github.com/gpu-mode/popcorn-cli) 后可直接提交到任意官方 GPU：

```bash
popcorn-cli submit submissions/conv2d_v3/submission.py --leaderboard conv2d_v3 --gpu A100 --mode leaderboard --no-tui
popcorn-cli submit submissions/histogram_v3/submission.py --leaderboard histogram_v3 --gpu A100 --mode leaderboard --no-tui
popcorn-cli submit submissions/grayscale_v3/submission.py --leaderboard grayscale_v3 --gpu H100 --mode leaderboard --no-tui
popcorn-cli submit submissions/vectoradd_v3/submission.py --leaderboard vectoradd_v3 --gpu A100 --mode leaderboard --no-tui
popcorn-cli submit submissions/matmul_v3/submission.py --leaderboard matmul_v3 --gpu L4 --mode leaderboard --no-tui
```

---

## 🗺️ 下一步计划（H100 & B200 专项突破）
- **Blackwell `sm_100` 专项**：引入 256-bit `ld.global.v8` / `st.global.v8` 访存指令、`256 MB` 全冷 L2 冲洗 + `cublasLtMatmulAlgoGetIds` 2-CTA Cluster 调优；
- **B200 `sort_v3` 突破**：针对 B200 `126 MB` L2 + `8 TB/s` 带宽重写零 Host 同步无锁 2-pass/3-pass Radix Sort；
- **切入高奖金专项赛**：用同一套 AI Agent 调度范式挑战 FP4/FP8 GEMM、MoE 与 Attention 推理算子。

---

## 📬 联系与交流
- **X (Twitter)**: [@Gprofessor516](https://x.com/Gprofessor516)
- **Discord**: `zabr_`
- **AI 工程指南**: [Hermes Engineering](https://hermes-engineering.dev/)
