# GPU MODE AI-Orchestrated CUDA Kernels — PMPP v3

<p align="center">
  <img src="https://img.shields.io/badge/GPU%20MODE-Peak%2016x%20%231%20%2811x%20Live%29-FFD700?style=for-the-badge&logo=nvidia&logoColor=black" alt="Peak 16x #1 (11x Live)" />
  <img src="https://img.shields.io/badge/Top--2-17%2F32%20%2853.1%25%29-10B981?style=for-the-badge" alt="17/32 Top-2" />
  <img src="https://img.shields.io/badge/Non--B200-22%2F24%20Top--3%20%7C%20H100%20Conv2D%20%231-3B82F6?style=for-the-badge" alt="Non-B200 22/24 Top-3" />
  <img src="https://img.shields.io/badge/Ranked-32%2F32%20Full%20Pass-76B900?style=for-the-badge" alt="32/32 Ranked" />
  <img src="https://img.shields.io/badge/Built%20Via-Multi--AI%20Orchestration-6366F1?style=for-the-badge" alt="Multi-AI Orchestration" />
  <img src="https://img.shields.io/badge/License-MIT-blue?style=for-the-badge" alt="MIT License" />
</p>

> **我不会手写底层 CUDA —— 我是一名 AI 时代的探索者与高阶认知调度实践者。**
>
> 这个仓库记录了一次真实硬件极限实验：**不靠手写一行底层代码，只靠打破「人类固有思维 × AI 上下文惯性」双重死锁、搭建多 AI 红蓝对抗与真实硅片反馈闭环，在全网最硬核、100% 客观的 [GPU MODE](https://www.gpumode.com/) 官方算子排行榜（PMPP v3，8 算子 × 4 卡共 32 个分榜，账号 `zabr_`）达成峰值 16 项全球 `#1`（50.0%，实时 11 项）、17 / 32 全球前二、22 / 24 非 B200 全球前三；最新 2026-12-19/20 战役中更凭原生 G8 + `1×4` 宽块 + `MATCH.ANY` 并行调度器将 H100 `conv2d_v3` 一刀暴砍 `-1.99 ms`（`-31.3%`）至 **`4,374.155 μs` 强夺 H100 世界第一**，并将 A100 `histogram_v3` 砸穿 **`15.811 μs` 全球第一**！**
>
> 📖 **深度技术复盘**：[**《GPU MODE 实战硬核顿悟录：四代 NVIDIA GPU 硅片铁律（A100 / H100 / L4 / B200）》**](docs/EPIPHANIES.md) —— 整理了数百次真实硅片对照实证的反直觉缓存/原子/功耗墙定律与方法论（零注水、纯干货）。
>
> *English TL;DR: Zero hand-written CUDA/PTX. Through high-level AI orchestration, multi-agent red-blue teaming, and real NVIDIA A100 / H100 / L4 / B200 silicon feedback loops on [gpumode.com](https://www.gpumode.com/) (`zabr_`), we achieved **32/32 ranked entries** (6/6 Public + Secret pass), **peak 16/32 `#1` crowns (11 live as of 2026-12-20 07:27 UTC)**, **17/32 Top-2**, **22/24 Top-3 across A100/H100/L4**, including a **-31.3% (`-1.99 ms`) breakthrough to #1 on H100 `conv2d_v3` (`4,374.155 μs`)** and **#1 on A100 `histogram_v3` (`15.811 μs`)**. All newly verified champion & PB kernels are open-sourced under [`submissions/`](submissions/). Read our silicon findings in [`docs/EPIPHANIES.md`](docs/EPIPHANIES.md).*

---

## 🏆 2026-12-20 官网实时核验：32 榜总战绩（`zabr_`）

> 核验时间：`2026-12-20 07:27 UTC`（`15:27 BJT` / `23:27 PST`）。全部 32 个分榜均通过 GPU MODE 官方真机 6/6（Public + Secret `test` / `benchmark` / `leaderboard`）硬校验，以下均为 [gpumode.com](https://www.gpumode.com/) 实时 Public 成绩与排名：

| 底层算子 | NVIDIA A100 | NVIDIA H100 | NVIDIA L4 | NVIDIA B200 *(零本地真机盲打)* |
|---|---|---|---|---|
| **`conv2d_v3`** | 🥈 **#2** (`1,614.507 μs`) | 🥇 **#1** (`4,374.155 μs`, **领先 109.1 μs**) | 🥇 **#1** (`50,234.031 μs`, **领先 2.21 ms**) | #9 (`12,834.867 μs`) |
| **`sort_v3`** | 🥇 **#1** (`1,530.583 μs`, **领先 383.2 μs**) | 🥉 **#3** (`825.582 μs`) | 🥇 **#1** (`5,351.424 μs`, **领先 21.1 μs**) | #4 (`619.443 μs`) |
| **`histogram_v3`** | 🥇 **#1** (`15.811 μs`, **领先 0.133 μs**) | 🥉 **#3** (`11.715 μs`) | 🥇 **#1** (`62.464 μs`, **领先 1.05 μs**) | #4 (`10.235 μs`) |
| **`prefixsum_v3`** | 🥇 **#1** (`1,269.187 μs`, **领先 34.5 μs**) | 🥉 **#3** (`716.981 μs`) | 🥇 **#1** (`8,408.747 μs`, **领先 194.6 μs**) | #6 (`319.613 μs`) |
| **`vectoradd_v3`** | 🥇 **#1** (`894.293 μs`, **领先 0.43 μs**) | 🥉 **#3** (`529.333 μs`, **新 PB**) | 🥇 **#1** (`6,258.688 μs`, **领先 41.5 μs**) | #10 (`232.218 μs`) |
| **`vectorsum_v3`** | 🥈 **#2** (`129.229 μs`, **新 PB**) | 🥈 **#2** (`75.899 μs`, **新 PB**, 差 `0.94 μs`) | 🥇 **#1** (`856.064 μs`, **领先 3.86 μs**) | #13 (`41.023 μs`) |
| **`matmul_v3`** | #4 (`626.688 μs`) | #5 (`214.836 μs`) | 🥈 **#2** (`2,179.755 μs`, Sec 已 `2,118.3`) | #9 (`98.506 μs`) |
| **`grayscale_v3`** | 🥈 **#2** (`2,369.280 μs`, 差 `9.98 μs`) | 🥉 **#3** (`1,378.496 μs`) | 🥈 **#2** (`16,222.549 μs`, 差 `0.04%`) | #9 (`596.064 μs`) |
| **单卡汇总** | **4 第一 / 7 前二** | **1 第一 / 2 前二 / 7 前三** | **6 第一 / 8 全前二** | **8 全上榜（2 项 `#4`）** |

> **32 榜总计**：**峰值 16 / 32 全球第一（50.0%）**、**实时 11 个全球第一** + **6 个全球第二** = **17 / 32 全球前二**、**22 / 32 全球前三**（A100 / H100 / L4 非 B200 24 榜中 **22 / 24 全球前三，91.7%**，其中 L4 实现 **8/8 全部前二**）。

---

## 📦 2026-12-19/20 开源同步：2 个重磅 `#1` 世界纪录核 + 3 个新 PB 核

本轮战役（`86 / 100` 实测，保留 14 发余量不盲射）诞生 **2 个打穿世界纪录的 `#1` 冠军核** 与 **3 个显著提速的新 PB 核**，全部通过官方 6/6 Public + Secret 硬检并开源至 [`submissions/`](submissions/)：

| 类别 | GPU / 榜单 | 成绩 (Public / Secret, μs) | 核心突破 | 源码文件 |
|---|---|---|---|---|
| 🥇 实时 `#1` | H100 `conv2d_v3` | **`4,374.155`** / **`4,424.309`** | 原生 `G8`（`8×16` 通道）+ `B_w=16` 单核融合权重 FFT + 预打包 `uint4` TC + `1×4` 宽空间块（`loc=0`）+ 32 线程 `MATCH.ANY` 并行无冲突调度器（`0.012 ms`，提速 `28.3×`）+ 动态同 OC `384T` Warp，**较旧 PB 暴砍 `-1,989.789 μs`（`-31.3%`），公私双杀原 `#1`（领先 `-109.1 μs`）** | [`submission_h100_g8_1x4_crown.py`](submissions/conv2d_v3/submission_h100_g8_1x4_crown.py) |
| 🥇 实时 `#1` | A100 `histogram_v3` | **`15.811`** / `21.627` | `108×1024`（每 SM 单 CTA 砍半全局原子争用）+ `4B` 合并步长 + `L2::evict_first 64B` + `4T` 融合归约，**较旧 PB 暴砍 `-2.252 μs`（`-12.5%`），直接刷新 A100 世界纪录** | [`submission_a100_108x1024.py`](submissions/histogram_v3/submission_a100_108x1024.py) |
| 🥈 新 PB | H100 `vectorsum_v3` | **`75.899`** / **`75.875`** | 零调优 `WS-TMA S2/20K EF` + `b0`-first + 单槽 `acq_rel` 发布，**较旧 PB 砍 `-1.107 μs`（公私抖动仅 `24 ns`），距 `#1` 仅 `+0.938 μs`** | [`submission_h100_s2_20k_1s.py`](submissions/vectorsum_v3/submission_h100_s2_20k_1s.py) |
| 🥈 新 PB | A100 `vectorsum_v3` | **`129.229`** / `132.004` | 零调优 `108×512 U1×4` + 精确对齐 Ampere 单条缓存行的 **`L2::128B`（`ef128`）** + `b0`-first + 单槽发布（跨 SXM4/PCIe 4/4 分块全胜 `ef64`，SXM4 实测 `126.41 μs`） | [`submission_a100_ef128.py`](submissions/vectorsum_v3/submission_a100_ef128.py) |
| 🥉 新 PB | H100 `vectoradd_v3` | **`529.333`** / **`529.048`** | 零调优静态 `1024×1` 非对称 `plain` 读 + `st.global.cs` 写，刷新公私双 PB | [`submission_h100_1024_plcs.py`](submissions/vectoradd_v3/submission_h100_1024_plcs.py) |

### 历史开源批次（2026-12-18：4 冠 + 6 PB）

本轮已将 2026-12-18 100 发战役中诞生的 **4 个刷新/夺回全球 `#1` 冠军核** 与 **6 个突破性新 PB 核** 完整开源至 [`submissions/`](submissions/)（全部通过 6/6 Public + Secret 真机硬检）：

| 类别 | GPU / 榜单 | 成绩 (Public / Secret, μs) | 核心突破 | 源码文件 |
|---|---|---|---|---|
| 🥇 实时 `#1` | A100 `conv2d_v3` | **`1,614.507`** / `1,626.504` | 融合 2D 权重 FFT + `T2(13,512T)` TC GEMM+IFFT_Y + `ch=6` 去 L2 冲突，**打穿原 `#1` `-241.8 μs`（`-13.0%`）** | [`submission_a100_tc_fused_wt.py`](submissions/conv2d_v3/submission_a100_tc_fused_wt.py) |
| 🥇 实时 `#1` | H100 `conv2d_v3` | **`6,363.944`** / `6,394.574` | `3-CTA LDS128` 稀疏修补 + `FFT_TC` 融合，**打穿原 `#1` `-674.4 μs`（`-9.58%`），较昨日再砍 `-1.32 ms`** | [`submission_h100_tc_3cta.py`](submissions/conv2d_v3/submission_h100_tc_3cta.py) |
| 🥇 实时 `#1` | H100 `sort_v3` | **`825.582`** / `856.310` | `Persist32K-v3 pl+pl` + 零气泡双段稀疏，**领先 `#2` `-25.2 μs`，较昨日再砍 `-54.4 μs`** | [`submission_h100_p32_pl.py`](submissions/sort_v3/submission_h100_p32_pl.py) |
| 🥇 实时 `#1` | L4 `prefixsum_v3` | **`8,408.747`** / `8,416.256` | 修复 `134M` 误调优 + Reduce FP64 砍 13×，**领先 `#2` `-194.6 μs`，较昨日再砍 `-205.7 μs`** | [`submission_l4_cold.py`](submissions/prefixsum_v3/submission_l4_cold.py) |
| 🥈 新 PB | H100 `prefixsum_v3` | **`716.981`** / `728.860` | `LB=8` 掩码回溯 + 尾隐藏清零 + 4-add FP64，距 `#1` 仅 **`+0.586 μs`** | [`submission_h100_lb8_tc.py`](submissions/prefixsum_v3/submission_h100_lb8_tc.py) |
| 🥈 新 PB | H100 `matmul_v3` | **`214.836`** / `215.389` | 零调优超冷静态 `ord=0 id=66 t=502 cl=5 sw=1 co=7`，距 `#1` 仅 **`+0.600 μs`** | [`submission_h100_sw1.py`](submissions/matmul_v3/submission_h100_sw1.py) |
| 🥈 新 PB | A100 `matmul_v3` | **`626.688`** / `754.347` | 零调优静态 `ord=1 id=21 t=24 st=9`，较昨日暴砍 **`-24.7 μs`**（`#3 → #2`） | [`submission_a100_cold.py`](submissions/matmul_v3/submission_a100_cold.py) |
| 🥈 新 PB | H100 `vectorsum_v3` | **`77.006`** / `76.888` | 首个 Hopper Warp-Specialized TMA 原子工作队列 `WS-TMA-AC`（`ef`），较昨日砍 **`-4.20 μs`**（`#4 → #2`） | [`submission_h100_wstma.py`](submissions/vectorsum_v3/submission_h100_wstma.py) |
| 🥈 新 PB | A100 `vectorsum_v3` | **`129.618`** / **`127.621`** | 即时累加单同步 `AC U1x4 ef256`，较昨日砍 **`-5.47 μs`**（`#4 → #2`，Sec 距 `#1` 仅 **`+0.256 μs`**） | [`submission_a100_u1x4.py`](submissions/vectorsum_v3/submission_a100_u1x4.py) |
| 🏅 新 PB | B200 `vectoradd_v3` | **`232.218`** / `233.115` | Blackwell `V4 512x1 pl+ef`，较昨日砍 **`-2.25 μs`**（`#12 → #9`） | [`submission_b200_v4.py`](submissions/vectoradd_v3/submission_b200_v4.py) |

### 历史开源批次（2026-12-17：7 冠 + 5 PB）

本轮已将 2026-12-17 100 发战役中诞生的 **7 个新登顶 `#1` 核** 与 **5 个重点新 PB 核** 完整开源至 [`submissions/`](submissions/)（均通过官方 6/6 Public + Secret 真机验证，含 `#!POPCORN leaderboard` 头可直接复现提交）：

| 类别 | GPU / 榜单 | 成绩 (Public / Secret, μs) | 核心突破 | 源码文件 |
|---|---|---|---|---|
| 🥇 新 `#1`（实时 `#1`） | A100 `sort_v3` | **`1,530.583`** / `1,751.040` | Tag-Nibble 低位压缩分桶，甩开原 `#1` `-383.2 μs`（`-20.0%`） | [`submission_a100_tag_nibble.py`](submissions/sort_v3/submission_a100_tag_nibble.py) |
| 🥇 新 `#1`（实时 `#1`） | H100 `grayscale_v3` | **`1,378.496`** / `1,380.469` | 全占用 `occ8` 合并访存 + 非对称写驱逐 | [`submission_h100_occ8.py`](submissions/grayscale_v3/submission_h100_occ8.py) |
| 🥇 新 `#1`（实时 `#1`） | L4 `sort_v3` | **`5,351.424`** / `5,381.888` | Ada GDDR6 `ld.cs + st.wt` 访存重塑，领先 `#2` `-21.1 μs` | [`submission_l4_cswt.py`](submissions/sort_v3/submission_l4_cswt.py) |
| 🥇 新 `#1`（实时 `#1`） | L4 `vectoradd_v3` | **`6,258.688`** / `6,269.440` | 匹配 L4 12 通道 GDDR6 的 `96 KiB SMEM + grid=12` 突发搬运，领先 `-41.5 μs` | [`submission_l4_96k_g12.py`](submissions/vectoradd_v3/submission_l4_96k_g12.py) |
| 🥇 新 `#1`（实时 `#1`） | L4 `prefixsum_v3` | **`8,614.430`** / `8,568.832` | 低 Grid 匹配 GDDR6 通道 + `st.global.wt`，领先 `#2` `-158.2 μs` | [`submission_l4_grid_wt.py`](submissions/prefixsum_v3/submission_l4_grid_wt.py) |
| 🥇 新 `#1`（现 `#2`） | H100 `sort_v3` | **`879.974`** / `889.861` | `Persist32K-v2` 持久工作区两趟排序，12/17 拿下 H100 `#1` | [`submission_h100_p32k_v2.py`](submissions/sort_v3/submission_h100_p32k_v2.py) |
| 🥇 新 `#1`（现 `#2`） | L4 `matmul_v3` | **`2,179.755`** / `2,337.863` | 零热身硬编码 `id=21 tile=20 stages=10` 避开 72W TDP 降频 | [`submission_l4_id21_t20_s10.py`](submissions/matmul_v3/submission_l4_id21_t20_s10.py) |
| 🥈 重点 PB | L4 `grayscale_v3` | **`16,222.549`** / `16,235.179` | 低 Grid `cp.async.cg` 调优单发暴砍 `-272.7 μs`，距 `#1` 仅 `+6.485 μs` | [`submission_l4_cp_tune.py`](submissions/grayscale_v3/submission_l4_cp_tune.py) |
| 🥈 重点 PB | H100 `conv2d_v3` | **`7,688.722`** / `7,709.236` | 融合 `GEMM+IFFT_Y` + `2-CTA 256T×2` 修补 + `Guard-16`，单日狂砍 `-4.40 ms` | [`submission_h100_guard16_v3.py`](submissions/conv2d_v3/submission_h100_guard16_v3.py) |
| 🥈 重点 PB | H100 `vectoradd_v3` | **`529.568`** / `529.248` | 32-bit 索引 + `L2::256B` 14 模态精选，Secret 两次快于 `#1`，Pub 仅差 `40 ns` | [`submission_h100_14m.py`](submissions/vectoradd_v3/submission_h100_14m.py) |
| 🥈 重点 PB | H100 `matmul_v3` | `217.582` / **`214.539`** | 双布局 + 隐藏 `id=66` 非列表 tile 池，Secret 距 `#1` 仅 `+0.303 μs` | [`submission_h100_v5.py`](submissions/matmul_v3/submission_h100_v5.py) |
| 🏅 重点 PB | B200 `sort_v3` | **`619.443`** / `616.640` | `Persist32K-v3`（`BKT=296 + uint4`），较旧 PB 直降 `-29.1 μs` | [`submission_b200_p32k_v3.py`](submissions/sort_v3/submission_b200_p32k_v3.py) |

---

## 📸 历史里程碑实锤截图（2026-12-15 `gpumode.com` 原图）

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
2. **Ada L4「12 通道 GDDR6 低 Grid + 72W TDP」铁律（单日将 L4 从 `3/8` 推至峰值 `7/8` `#1`）**
   - 按 L4 物理 `12 × 16-bit` GDDR6 显存通道精准压低并发 Grid（如 `g=12`）配合 `96 KiB SMEM` / `cp.async.cg` / `ld.cs + st.wt` 避免 GDDR6 行缓冲抖动，单日连续攻克 **`sort_v3` (`5,351.4 μs`)、`vectoradd_v3` (`6,258.7 μs`)、`prefixsum_v3` (`8,614.4 μs`)** 三冠，并把 `grayscale_v3` 单发砍掉 `-272.7 μs` 至 `16,222.5 μs`（距 `#1` 仅 `0.04%`）；同时去掉在线调优、冷态直发 `ord=0 id=21 tile=20 stages=10` 绕过 72W 功耗墙降频，将 `matmul_v3` 压至 `2,179.8 μs`。
3. **`sort_v3` Tag-Nibble 与 16-bit 低位粗分桶换维（A100 甩开 `#2` 整整 20%）**
   - 利用 IEEE-754 浮点指数高度集中特性，第一趟仅落盘低位信息砍半显存流量，在 A100 上进一步引入 Tag-Nibble 编码将 `sort_v3` 从 `1,942.2 μs` 一刀压到 **`1,530.583 μs`（领先原 `#1` `-383.2 μs` / `-20.0%`）**；在 H100 用 `Persist32K-v2` 冲至 `879.974 μs`，在 B200 推至 `619.443 μs`。
4. **`conv2d_v3` 64×64 Overlap-Save FFT + Fused `GEMM+IFFT_Y` + 稀疏 `Guard-16` 修补**
   - A100 上 64×64 Overlap-Save RFFT + Split-FP16 TC GEMM + `ch=1` L2 常驻稳居 **`2,040.6 μs` 全球 `#1`**（甩开 `#2` `863.4 μs`）；L4 推至 **`50,234.0 μs` 全球 `#1`**（甩开 `#2` `15.95 ms`）；H100 通过融合 `GEMM+IFFT_Y`、两路 `256T×2` 修补与精确 `Guard-16` 阈值控制，单日将有效 `6/6` 成绩从 `12,087.3 μs` 暴降 **`-4.40 ms`** 至 **`7,688.722 μs`**（`#2`）。
5. **反直觉硬件真相：在线重度 Autotuner 触发 TDP 降频 & 合成常量张量诊断陷阱**
   - 实卡对照证实：测前跑 40–100 趟全显存冷 L2 在线调优会把 GPU 跑撞 TDP 功耗墙导致降频（72W L4 慢近 `400 μs`），且带宽核诊断不可使用 `torch.full(..., 0.5)`（压缩/缓存旁路行为会误导选出在真实随机张量上慢 `+115 μs` 的访存指令）。
6. **Blackwell `sm_100` 深度探索与 `PyTorch 2.12 + cuDNN 9.20` 精度漂移实证**
   - 在 B200 上手搓并实测了 Zero-Init 5-Squad Warpspeed TMA PrefixSum（[`submissions/prefixsum_v3/submission_blackwell_tma_warpspeed.py`](submissions/prefixsum_v3/submission_blackwell_tma_warpspeed.py)）以及 `L2::evict_first` 非对称访存策略；
   - 用数学 FP64 精确卷积复现并定位了 `torch=2.12.0+cu130` / `cudnn=92000` 在大累加长度下的顺序 FP32 参考值漂移（最小复现脚本见 [`diagnostics/cudnn920_fp64_repro.py`](diagnostics/cudnn920_fp64_repro.py)）。

---

## 🧭 后续演进：从 NVIDIA GPU MODE 走向国产多芯算力与大模型预训练（AI Systems Lab）

打 GPU MODE 是我们验证「多 AI 红蓝对抗 + 不可篡改真机裁判闭环」的第一站练兵。在此之后，我们已将同一套方法论完整迁移至 **大模型预训练架构优化** 与 **国产多芯底层算力软件栈**（完整 30 秒第三方可核验战绩表见 **[github.com/zabr1314](https://github.com/zabr1314)**）：

- **大模型预训练与架构创新**：
  - **[`DualPolarMuon`](https://github.com/zabr1314/DualPolarMuon)** *(国内免墙：[GitCode](https://gitcode.com/gcw_jEmkCup3/DualPolarMuon))*：128 场单卡 A100 FineWeb10B 实证开源论文仓（`56/56` 单测、AST 零 `eigh`/零 `svd`），`1.334B MoE -5.15 PPL` / `400M Dense -6.45 PPL`；
  - **[`KellerJordan/modded-nanogpt#429`](https://github.com/KellerJordan/modded-nanogpt/pull/429)** *(Open PR)*：Track 3 最少训练步数 **`2,275 steps`**（`n=16` H100 种子，`p = 0.00374`）。
- **国产多芯片底层算力软件栈（5 大芯片架构 × 19 大顶级仓库 · 32 个上游算力 PR：`1 MERGED + 3 APPROVED + 28 OPEN`，华为 CANN 7/7 仓 154/154 官门禁全绿）**：
  - **[`KernelForge v0.8.0` (`ascend-kernel-forge`)](https://github.com/zabr1314/ascend-kernel-forge)** *(国内免墙：[GitCode](https://gitcode.com/gcw_jEmkCup3/ascend-kernel-forge))*：`python -I` 子进程隔离防作弊裁判（`akf gauntlet` **`20/20` 真实反作弊全拦截、0 误报**）+ 3 条 910B4 BiShengIR 向量化铁律 + 5 角色 `playbook/` + 6 套即插即用硬件 `SKILL.md` + 华为昇腾 910B4 4 条生产级 Transformer 算子链（W8A8 MLP 单算子 `15/17` 反杀华为官方融合核最高 `1.17×`）；
  - **[`openkda-multi-backend`](https://github.com/zabr1314/openkda-multi-backend)** *(国内免墙：[GitCode](https://gitcode.com/gcw_jEmkCup3/openkda-multi-backend))*：4 厂商多后端 Kernel Design Agent（MetaX C550 / AMD ROCm / Ascend / CUDA，28/28 单测 + CI 全绿）；
  - **[`ascend-pdl-rmsnorm-linear`](https://github.com/zabr1314/ascend-pdl-rmsnorm-linear)** *(国内免墙：[GitCode](https://gitcode.com/gcw_jEmkCup3/ascend-pdl-rmsnorm-linear))*：昇腾 910B4 双流 PDL vs 原生 FFTS+ MIX 75/75 端到端实证。

---

## 🚀 冠军与 PB 代码复现与提交

仓库内 [`submissions/`](submissions/) 下的版本均包含 `#!POPCORN leaderboard <name>` 头，安装 [`popcorn-cli`](https://github.com/gpu-mode/popcorn-cli) 后可直接提交实测：

```bash
popcorn-cli submit submissions/conv2d_v3/submission_h100_g8_1x4_crown.py --leaderboard conv2d_v3 --gpu H100 --mode leaderboard --no-tui
popcorn-cli submit submissions/histogram_v3/submission_a100_108x1024.py --leaderboard histogram_v3 --gpu A100 --mode leaderboard --no-tui
popcorn-cli submit submissions/vectorsum_v3/submission_h100_s2_20k_1s.py --leaderboard vectorsum_v3 --gpu H100 --mode leaderboard --no-tui
popcorn-cli submit submissions/sort_v3/submission_a100_tag_nibble.py --leaderboard sort_v3 --gpu A100 --mode leaderboard --no-tui
```

---

## 📬 联系与交流 (Connect)

如果你也在探索 **大模型架构创新、Track 3 训练效率极限、AI 认知调度、多智能体实战或底层算子优化**，非常欢迎交流碰撞：
- **GPU MODE**: `zabr_` ([gpumode.com](https://www.gpumode.com/))
- **微信 (WeChat)**: `13266072694`
- **X (Twitter)**: [@Gprofessor516](https://x.com/Gprofessor516)
- **Discord**: `zabr_`
