# GPU MODE AI-Orchestrated CUDA Kernels — PMPP v3

<p align="center">
  <img src="https://img.shields.io/badge/GPU%20MODE-Peak%2015x%20%231%20(11x%20Live)-FFD700?style=for-the-badge&logo=nvidia&logoColor=black" alt="Peak 15x #1 (11x Live)" />
  <img src="https://img.shields.io/badge/Top--2-21%2F32%20(65.6%25)-10B981?style=for-the-badge" alt="21/32 Top-2" />
  <img src="https://img.shields.io/badge/H100%20%26%20L4-16%2F16%20All%20Top--3-3B82F6?style=for-the-badge" alt="H100 & L4 16/16 Top-3" />
  <img src="https://img.shields.io/badge/Ranked-32%2F32%20Full%20Pass-76B900?style=for-the-badge" alt="32/32 Ranked" />
  <img src="https://img.shields.io/badge/Built%20Via-Multi--AI%20Orchestration-6366F1?style=for-the-badge" alt="Multi-AI Orchestration" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="MIT License" />
</p>

> **我不会手写底层 CUDA —— 我是一名 AI 时代的探索者与高阶认知调度实践者。**
>
> 这个仓库记录了一次真实硬件极限实验：**不靠手写一行底层代码，只靠打破「人类固有思维 × AI 上下文惯性」双重死锁、搭建多 AI 红蓝对抗与真实硅片反馈闭环，在全网最硬核、100% 客观的 [GPU MODE](https://www.gpumode.com/) 官方算子排行榜（PMPP v3，8 算子 × 4 卡共 32 个分榜，账号 `zabr_`）达成峰值 15 项全球 `#1`（实时 11 项）、21 / 32 全球前二、23 / 32 全球前三、H100 + L4 双卡 16 / 16 全员全球前三，并在零本地真机纯盲打条件下将 B200 直方图压至 `10.235 μs`。**
>
> 📖 **深度技术复盘**：[**《GPU MODE 实战硬核顿悟录：四代 NVIDIA GPU 硅片铁律（A100 / H100 / L4 / B200）》**](docs/EPIPHANIES.md) —— 整理了数百次真实硅片对照实证的反直觉缓存/原子/功耗墙定律与方法论（零注水、纯干货）。
>
> *English TL;DR: Zero hand-written CUDA/PTX. Through high-level AI orchestration, multi-agent red-blue teaming, and real NVIDIA A100 / H100 / L4 / B200 silicon feedback loops on [gpumode.com](https://www.gpumode.com/) (`zabr_`), we achieved **32/32 ranked entries** (6/6 Public + Secret pass), **peak 15 `#1` crowns (11 live)**, **21/32 Top-2 (65.6%)**, **23/32 Top-3 (71.9%)**, **16/16 Top-3 sweep across both H100 & L4**, and **blind-coded B200 `histogram_v3` down to `10.235 μs`** without owning a local B200. Read our hardware lessons in [`docs/EPIPHANIES.md`](docs/EPIPHANIES.md).*

---

## 🏆 2026-12-15 官网实时核验：32 榜总战绩（`zabr_`）

全部 32 个分榜均通过 GPU MODE 官方真机 6/6（Public + Secret `test` / `benchmark` / `leaderboard`）硬校验，以下均为 [gpumode.com](https://www.gpumode.com/) 实时 Public 成绩与排名：

| 底层算子 | NVIDIA A100 | NVIDIA H100 | NVIDIA L4 | NVIDIA B200 *(零本地真机盲打)* |
|---|---|---|---|---|
| **`sort_v3`** | 🥇 **#1** (`1,942.2 μs`) | 🥈 **#2** (`901.5 μs`, 差 3.78 μs) | 🥇 **#1** (`5,438.1 μs`) | #5 (`752.4 μs`) |
| **`histogram_v3`** | 🥇 **#1** (`18.06 μs`) | 🥇 **#1** (`11.74 μs`) | 🥇 **#1** (`62.46 μs`) | #4 (`10.235 μs`) |
| **`prefixsum_v3`** | 🥇 **#1** (`1,269.2 μs`) | 🥈 **#2** (`718.1 μs`, 差 1.70 μs) | 🥉 **#3** (`8,839.5 μs`) | #6 (`319.6 μs`) |
| **`matmul_v3`** | 🥇 **#1** (`651.4 μs`) | 🥈 **#2** (`215.0 μs`, 差 0.37%) | 🥇 **#1** (`2,252.7 μs`) | #7 (`98.5 μs`) |
| **`vectoradd_v3`** | 🥇 **#1** (`895.3 μs`) | 🥈 **#2** (`529.8 μs`, 差 0.06%) | 🥈 **#2** (`6,534.1 μs`) | #12 (`234.5 μs`) |
| **`conv2d_v3`** | 🥇 **#1** (`2,040.6 μs`, 领先 863 μs) | 🥈 **#2** (`15,596.7 μs`) | 🥈 **#2** (`75.37 ms`, 单日砍 42.8%) | #7 (`12,834.9 μs`) |
| **`vectorsum_v3`** | #4 (`135.1 μs`) | 🥉 **#3** (`81.21 μs`, 差 0.86%) | 🥇 **#1** (`856.1 μs`) | #12 (`41.02 μs`) |
| **`grayscale_v3`** | 🥈 **#2** (`2,369.3 μs`, 差 0.42%) | 🥈 **#2** (`1,379.9 μs`, 差 0.02%) | 🥈 **#2** (`16,495 μs`) | #8 (`596.1 μs`, 差 1.36%) |
| **单卡汇总** | **6 第一 / 7 前二** | **1 第一 / 7 前二 / 8 全前三** | **4 第一 / 7 前二 / 8 全前三** | **8 全上榜（盲打持续攻坚中）** |

> **32 榜总计**：**实时 11 个全球第一（峰值 15 个）** + **10 个全球第二** + **2 个全球第三** = **21 / 32 全球前二（65.6%）**、**23 / 32 全球前三（71.9%）**；在 A100 / H100 / L4 三代架构的 24 榜中拿下 **21 / 24 全球前二（87.5%）**、**23 / 24 全球前三（95.8%）**，且 **H100 与 L4 双卡 16 / 16 全员全球前三**；H100 未登顶的 7 榜中有 6 榜贴脸第一（其中 4 榜咬在 **1 微秒以内**：`grayscale` `+0.235 μs`、`vectoradd` `+0.315 μs`、`vectorsum` `+0.695 μs`、`matmul` `+0.792 μs`）。

*(注：当前仍在持续从第一性原理重写核心架构冲刺剩余未登顶分榜；公开版早期基线保留在 [`submissions/`](submissions/)，完整硅片硬件规律总结见 [`docs/EPIPHANIES.md`](docs/EPIPHANIES.md)；本轮冲榜中的未结赛实验核暂不公开，待收官后统一整理开源。)*

---

## 📸 全部 8 大算子 · 9 张 `gpumode.com` 官网实时原图实锤

| `sort_v3` — H100 / A100 / L4 三卡全 `#1`（L4 近 2× 碾压） | `histogram_v3` — H100 / A100 / L4 三卡全 `#1` |
|---|---|
| ![sort_v3 H100 A100 L4 #1](assets/dec15/01_sort_rank1_h100_a100_l4.png) | ![histogram_v3 H100 A100 L4 #1](assets/dec15/02_histogram_rank1_h100_a100_l4.png) |

| `conv2d_v3` — A100 `#1`（`2040.6 μs`，甩开 `#2` 863 μs）+ H100 `#2` | `prefixsum_v3` — H100 `#1` & A100 `#1` 双榜首 |
|---|---|
| ![conv2d_v3 A100 #1](assets/dec15/03_conv2d_rank1_a100.png) | ![prefixsum_v3 H100 A100 #1](assets/dec15/04_prefixsum_rank1_h100_a100.png) |

| `matmul_v3` — A100 & L4 双 `#1` + H100 `#2`（差 `0.792 μs`） | `vectoradd_v3` — A100 `#1` + H100 `#2`（差 `0.315 μs`） |
|---|---|
| ![matmul_v3 A100 L4 #1](assets/dec15/05_matmul_rank1_a100_l4.png) | ![vectoradd_v3 A100 #1](assets/dec15/06_vectoradd_rank1_a100.png) |

| `vectorsum_v3` — L4 `#1` + H100 `#3`（差 `0.695 μs`） | `histogram_v3` — 零真机盲打 B200 `#3`（距第一仅差 32 ns） |
|---|---|
| ![vectorsum_v3 L4 #1](assets/dec15/07_vectorsum_rank1_l4.png) | ![histogram_v3 B200 #3 32ns](assets/dec15/08_histogram_b200_rank3_32ns.png) |

| `grayscale_v3` — H100 `#2`（差 `0.235 μs` / 0.02%）+ A100 `#2` |
|---|
| <img src="assets/dec15/09_grayscale_rank2_h100_a100.png" width="520" /> |

---

## 💡 关键突破与反直觉硅片发现

1. **打破「专家固有思维 × AI 上下文惯性」双重死锁**
   - 沿旧思路调参、微调 block size 永远只能抠出 1–5% 的边角；真正拉开代差靠的是**跳出既有范式换维重写** + **多 AI 红蓝对抗（一侧探索写核、一侧专做边界审计与主机确定性回放校验）**。
2. **`sort_v3` 16-bit 低位粗分桶换维（15 分钟反杀三卡全球第一）**
   - 传统 32-bit 4-pass 基数排序需反复搬运 400 MB 浮点数；利用 IEEE-754 浮点指数分布特征，第一趟仅写 **16-bit 粗分桶低位**直接砍半显存流量，第二趟在共享内存用压缩直方图无损展开，并复用持久工作区消除 260 MB/次分配开销——一发代码横扫 **H100 (`901.5 μs`)、A100 (`1,942.2 μs`，Secret `1,641.0 μs`)、L4 (`5,438.1 μs`，快第二名近 2 倍)** 三卡 `#1`。
3. **`conv2d_v3` 64×64 重叠保留 2D FFT + 分精度 Tensor Core 矩阵乘**
   - 面对 `32×32` 大卷积核放弃暴力直接卷积，在 A100 上用 64×64 Overlap-Save RFFT + Split-FP16 TC GEMM + `ch=1` L2 常驻优化，一路从 `3,102 μs` 推进至 **`2,040.6 μs`** 稳居全球 `#1`，领先第二名整整 **`863.4 μs`**。
4. **反直觉硬件真相：在线重度 Autotuner 触发 TDP 温控/功耗墙反而变慢**
   - 实卡对照证实：测前跑 40–100 趟全显存冷 L2 在线自动调优会把 GPU 跑撞 TDP 功耗墙导致 Boost 降频（H100 慢 `4.9 μs`、A100 慢 `16.4 μs`、72W 功耗墙 L4 更是慢了整整 `396 μs`）。改用「零调优冷态（Zero-Tune Cold-Chip）」静态核后在极限带宽算子上显著反超。
5. **Blackwell `sm_100` 深度探索与 `PyTorch 2.12 + cuDNN 9.20` 精度漂移实证**
   - 在 B200 上手搓并实测了 Zero-Init 5-Squad Warpspeed TMA PrefixSum（[`submissions/prefixsum_v3/submission_blackwell_tma_warpspeed.py`](submissions/prefixsum_v3/submission_blackwell_tma_warpspeed.py)）以及 `L2::evict_first` 访存策略；
   - 用数学 FP64 精确卷积复现并定位了 `torch=2.12.0+cu130` / `cudnn=92000` 在大累加长度下的顺序 FP32 参考值漂移（最小复现脚本见 [`diagnostics/cudnn920_fp64_repro.py`](diagnostics/cudnn920_fp64_repro.py)）。

---

## 🧭 下一站：大模型训练效率与架构创新（From-Zero Frontier）

打 GPU MODE 只是我从零开始研究 AI 底层系统与高维认知调度的第一站练兵。

深度使用最前沿模型让我切身感受到底层生态与顶级模型能力的贴身肉搏——我真心希望中国大模型能够追上并超越前沿，不在这个时代掉队。目前我已经用极其有限的算力资源，**一边全力冲击大模型训练效率最硬核的开源世界纪录竞赛 Track 3（`modded-nanogpt` 最少训练步数）世界第一，一边探索真正能打破旧范式的新一代大模型架构**。

---

## 🚀 早期基线代码复现与提交

仓库内 [`submissions/`](submissions/) 下的公开基线版本均包含 `#!POPCORN leaderboard <name>` 头，安装 [`popcorn-cli`](https://github.com/gpu-mode/popcorn-cli) 后可直接提交实测：

```bash
popcorn-cli submit submissions/matmul_v3/submission.py --leaderboard matmul_v3 --gpu A100 --mode leaderboard --no-tui
popcorn-cli submit submissions/histogram_v3/submission.py --leaderboard histogram_v3 --gpu A100 --mode leaderboard --no-tui
popcorn-cli submit submissions/vectoradd_v3/submission.py --leaderboard vectoradd_v3 --gpu A100 --mode leaderboard --no-tui
```

---

## 📬 联系与交流 (Connect)

如果你也在探索 **大模型架构创新、Track 3 训练效率极限、AI 认知调度、多智能体实战或底层算子优化**，非常欢迎交流碰撞：
- **GPU MODE**: `zabr_` ([gpumode.com](https://www.gpumode.com/))
- **微信 (WeChat)**: `13266072694`
- **X (Twitter)**: [@Gprofessor516](https://x.com/Gprofessor516)
- **Discord**: `zabr_`
