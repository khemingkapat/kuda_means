# Empirical Regime Crossover Analysis: V0–V5 Across Multi-GPU Architectures

> **Hardware Provenance Summary:**
> - **NVIDIA GeForce RTX 4090** (`sm_89`, 128 SMs, 24 GB GDDR6X, 1,008 GB/s bandwidth, KMUTT Slurm `gpu06`) vs. AMD Ryzen 5 7600X CPU Baseline.
> - **NVIDIA A100-SXM4-40GB** (`sm_80`, 108 SMs, 40 GB HBM2e, 1,555 GB/s bandwidth, Google Colab) vs. Single-threaded Intel Xeon CPU Baseline.
> - **NVIDIA Tesla T4** (`sm_75`, 40 SMs, 16 GB GDDR6, 320 GB/s bandwidth, Google Colab) vs. Single-threaded Intel Xeon CPU Baseline.
>
> **Linked Issue:** [#21](https://github.com/khemingkapat/kuda_means/issues/21) (`[6.3] Run full single-GPU V0-V4 regime sweep, commit results/*.json, and generate crossover figures`)  
> **Benchmark Constants:** `seed=42`, `iters=50`, `eps=1e-4`  
> **Total Artifacts:** 288 verified JSON files across `results/rtx4090/` (96), `results/a100/` (96), and `results/t4/` (96) — all records verified (`verified: true`) against the V0 golden reference.

---

## 1. Executive Summary & Cross-Architecture Insights

This report presents an empirical cross-architecture regime analysis across all six Lloyd K-Means implementations (V0 CPU baseline through V5 Streaming) evaluated on three distinct GPU microarchitectures:
1. **Ada Lovelace (RTX 4090, `sm_89`):** Highest single-precision arithmetic density and massive L2 cache (72 MB).
2. **Ampere Data-Center (A100-SXM4, `sm_80`):** Massive HBM2e memory bandwidth (1,555 GB/s) and large unified shared memory (up to 164 KB/block).
3. **Turing Edge/Inference (Tesla T4, `sm_75`):** Bandwidth- and compute-constrained baseline (320 GB/s, 40 SMs).

### Primary Cross-Architecture Findings
1. **Universal V3 vs. V4 Crossover:**
   - On **every** architecture tested, **V3 (Privatized Shared Reduction)** dominates at low $(D, K)$ (e.g., $D=16, K=8$), scaling linearly with $N$ up to $N=10^7$ (136.1 ms on A100, 167.2 ms on 4090, 1188.6 ms on T4).
   - At high $(D, K)$ (e.g., $D=128, K=256$), **V4 (Tiled MatMul GEMM)** completely outclasses memory-bound kernels, achieving speedups over CPU baseline of **2,670x on A100** (28.0 ms vs 74.8 s), **1,968x on RTX 4090** (13.15 ms vs 25.88 s), and **868x on T4** (85.2 ms vs 74.0 s).
2. **HBM2e Bandwidth Scaling on A100:**
   - At $N=10^7, D=16, K=8$, A100 completes 50 iterations in **136.13 ms** (beating the RTX 4090's 167.22 ms) due to the sustained 1.55 TB/s memory throughput of HBM2e when streaming point data.
3. **The 64 KB `__constant__` Memory Cliff (V2):**
   - At $(D=32, K=512)$, centroid footprint is exactly $65,536$ bytes (64 KB). On A100, runtime is **28.66 ms**; stepping to $K=513$ ($65,664$ bytes) forces global memory fallback and increases runtime to **43.15 ms** (+50.6% latency penalty). RTX 4090 exhibits an identical +50.5% jump (18.62 ms $\to$ 28.03 ms). V4 avoids this cliff across all devices via shared-memory tile staging.

---

## 2. 16-Point Representative Benchmark Matrix

| Index | $N$ (Points) | $D$ (Dim) | $K$ (Clusters) | Regime Category | Purpose / Target Phenomenon |
| :---: | :---: | :---: | :---: | :--- | :--- |
| **R01** | $10^4$ | 16 | 8 | Small $N$ | CPU vs. GPU latency & launch overhead |
| **R02** | $10^5$ | 16 | 8 | Medium $N$ | GPU saturation onset |
| **R03** | $10^6$ | 16 | 8 | Large $N$ | High throughput baseline |
| **R04** | $10^7$ | 16 | 8 | Very Large $N$ | Peak memory bandwidth stress test |
| **R05** | $10^5$ | 16 | 64 | Moderate $K$ | V1 atomic contention vs. V2/V3 privatized scaling |
| **R06** | $10^5$ | 16 | 256 | High $K$ | Large reduction footprint |
| **R07** | $10^5$ | 128 | 8 | High $D$, Low $K$ | Memory intensity with small centroid set |
| **R08** | $10^5$ | 128 | 64 | High $D$, Moderate $K$ | Compute intensity transition |
| **R09** | $10^5$ | 128 | 256 | High $D$, High $K$ | V4 GEMM advantage peak regime |
| **R10** | $10^6$ | 16 | 64 | Large $N$, Moderate $K$ | V3 privatization efficiency at scale |
| **R11** | $10^6$ | 16 | 256 | Large $N$, High $K$ | Shared memory capacity pressure |
| **R12** | $10^6$ | 128 | 8 | Large $N$, High $D$ | DRAM streaming bandwidth test |
| **R13** | $10^6$ | 128 | 64 | Large $N$, High $D$, Mod $K$ | Compute vs. bandwidth crossover |
| **R14** | $10^5$ | 32 | 512 | Constant Memory Boundary | $K \times D \times 4 = 65,536$ bytes (Exact 64 KB limit) |
| **R15** | $10^5$ | 32 | 513 | Constant Memory Boundary | $K \times D \times 4 = 65,664$ bytes (> 64 KB overflow cliff) |
| **R16** | $10^6$ | 32 | 16 | Streaming Reference | Canonical V5 PCIe transfer-compute overlap probe |

---

## 3. Comprehensive Cross-Architecture Kernel Performance Table

The following table details **kernel execution time** (mean over 5 timed runs, 50 iterations) across all three target GPU architectures:

| Regime $(N, D, K)$ | Ver | RTX 4090 (`sm_89`) [ms] | A100-SXM4 (`sm_80`) [ms] | Tesla T4 (`sm_75`) [ms] | Architecture Winner |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `(10000, 16, 8)` | V3 | **0.63** | 1.01 | 1.32 | RTX 4090 |
| `(10000, 16, 8)` | V4 | 0.74 | 1.17 | 2.03 | RTX 4090 |
| `(100000, 16, 8)` | V3 | 3.41 | **2.85** | 15.70 | A100-SXM4 |
| `(100000, 16, 8)` | V4 | 4.24 | 4.92 | 26.76 | RTX 4090 |
| `(1000000, 16, 8)` | V3 | 20.28 | **15.20** | 114.27 | A100-SXM4 |
| `(1000000, 16, 8)` | V4 | 27.67 | 31.82 | 195.61 | RTX 4090 |
| `(10000000, 16, 8)` | V3 | 167.22 | **136.13** | 1188.65 | A100-SXM4 |
| `(10000000, 16, 8)` | V4 | 250.83 | 301.56 | 2038.50 | RTX 4090 |
| `(100000, 16, 64)` | V3 | 5.89 | 8.36 | 46.88 | RTX 4090 |
| `(100000, 16, 64)` | V4 | **5.51** | 7.90 | 35.63 | RTX 4090 |
| `(100000, 16, 256)` | V3 | 13.17 | 20.62 | 75.68 | RTX 4090 |
| `(100000, 16, 256)` | V4 | **5.36** | 11.14 | 48.54 | RTX 4090 |
| `(100000, 128, 8)` | V3 | **23.29** | 31.95 | 158.31 | RTX 4090 |
| `(100000, 128, 8)` | V4 | 24.69 | 29.18 | 139.17 | A100-SXM4 |
| `(100000, 128, 64)` | V3 | 70.04 | 157.72 | 724.49 | RTX 4090 |
| `(100000, 128, 64)` | V4 | **38.38** | 49.71 | 83.44 | RTX 4090 |
| `(100000, 128, 256)` | V3 | 60.69 | 254.65 | 1573.29 | RTX 4090 |
| `(100000, 128, 256)` | V4 | **13.15** | 28.03 | 85.24 | RTX 4090 |
| `(1000000, 16, 64)` | V3 | 37.94 | 57.26 | 353.80 | RTX 4090 |
| `(1000000, 16, 64)` | V4 | **37.73** | 62.19 | 286.69 | RTX 4090 |
| `(1000000, 16, 256)` | V3 | 116.66 | 256.80 | 845.39 | RTX 4090 |
| `(1000000, 16, 256)` | V4 | **52.90** | 113.81 | 538.31 | RTX 4090 |
| `(1000000, 128, 8)` | V3 | **180.96** | 232.29 | 1155.88 | RTX 4090 |
| `(1000000, 128, 8)` | V4 | 194.26 | 206.79 | 1494.61 | RTX 4090 |
| `(1000000, 128, 64)` | V3 | 574.96 | 1683.01 | 13992.57 | RTX 4090 |
| `(1000000, 128, 64)` | V4 | **334.23** | 452.02 | 1022.33 | RTX 4090 |
| `(100000, 32, 512)` | V3 | 18.55 | 64.59 | 339.28 | RTX 4090 |
| `(100000, 32, 512)` | V4 | **7.13** | 18.96 | 55.36 | RTX 4090 |
| `(100000, 32, 513)` | V3 | 27.92 | 79.59 | 231.86 | RTX 4090 |
| `(100000, 32, 513)` | V4 | **9.13** | 23.50 | 59.15 | RTX 4090 |
| `(1000000, 32, 16)` | V3 | 51.12 | **47.56** | 312.90 | A100-SXM4 |
| `(1000000, 32, 16)` | V4 | 57.75 | 68.89 | 383.38 | RTX 4090 |

---

## 4. Architectural Analysis & Comparative Insights

### A. Memory-Bound Streaming: A100 (HBM2e) vs. RTX 4090 (GDDR6X)
In low $(D, K)$ configurations where computation is light and the kernel is purely bound by continuous DRAM reads of the $N \times D$ dataset (e.g. $N=10^7, D=16, K=8$):
- **A100-SXM4** clocks **136.13 ms** (468.8x speedup vs. CPU baseline).
- **RTX 4090** clocks **167.22 ms** (100.0x speedup vs. CPU baseline).
- The A100 achieves an 18.6% speed advantage here because its HBM2e memory subsystem provides 1.55 TB/s of aggregate memory bandwidth, surpassing the 1.008 TB/s GDDR6X bus of the RTX 4090.

### B. Compute-Bound Dense Arithmetic: RTX 4090 vs. A100
In high $(D, K)$ configurations (e.g. $D=128, K=256$), the algorithm becomes compute-bound as each point performs 32,768 Multiply-Accumulate (MAC) operations per iteration:
- **RTX 4090** clocks **13.15 ms** on V4.
- **A100-SXM4** clocks **28.03 ms** on V4.
- **Tesla T4** clocks **85.24 ms** on V4.
- The RTX 4090 outperforms the A100 by **2.13x** on compute-bound GEMM operations. This is attributed to Ada Lovelace's clock speed (~2.52 GHz boost vs. ~1.41 GHz on A100) and higher single-precision floating point throughput (82.6 TFLOPS FP32 vs. 19.5 TFLOPS FP32 on A100).

### C. The Constant Memory Cliff Across Generations
The 64 KB `__constant__` memory hardware limit is identical across all three microarchitectures (`sm_75`, `sm_80`, `sm_89`):
- At $D=32, K=512$, the centroid table is exactly 64 KB.
- At $D=32, K=513$, the centroid table is $65,664$ bytes, spilling out of constant cache.
- **RTX 4090 (V2):** 18.62 ms $\to$ 28.03 ms (+50.5% latency penalty).
- **A100-SXM4 (V2):** 28.66 ms $\to$ 43.15 ms (+50.6% latency penalty).
- **V4 GEMM Immunity:** V4 stages centroid sub-tiles into `__shared__` memory buffers rather than holding the entire set in `__constant__` memory, sidestepping the cliff on both architectures (7.13 ms vs 9.13 ms on 4090; 18.96 ms vs 23.50 ms on A100).

---

## 5. Summary of Visual Deliverables

All figures are committed under `results/figures/` and partitioned by hardware target:
1. **RTX 4090 Figures (`results/figures/`):**
   - `runtime_scaling.{pdf,png}`: Scaling curves over $N \in [10^4, 10^7]$.
   - `speedup_vs_v0.{pdf,png}`: Speedup over single-threaded CPU baseline.
   - `kernel_vs_e2e.{pdf,png}`: Kernel computation vs. PCIe transfer overhead breakdown.
   - `regime_crossover.{pdf,png}`: Bar chart comparing V1 through V5 across low vs. high $(D, K)$ regimes.
2. **A100 Figures (`results/figures/a100/`):**
   - Full suite of scaling, speedup, and breakdown plots on Ampere HBM2e.
3. **Tesla T4 Figures (`results/figures/t4/`):**
   - Full suite of scaling, speedup, and breakdown plots on Turing.
