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
1. **V3 Dominance on Low $(D, K)$ Scaling:**
   - In low-dimensional, few-cluster workloads ($D=16, K=8$), **V3 (Privatized Shared Reduction)** scales near-linearly across $N \in [10^4, 10^7]$ points.
   - At $N=10^7$, **A100-SXM4 takes 136.13 ms** (beating the RTX 4090's 167.22 ms and T4's 1,188.65 ms) due to the sustained 1.55 TB/s throughput of HBM2e memory when streaming 10 million point coordinates from DRAM.
2. **Compute-Bound Transition (V4 Tiled MatMul GEMM Wins on Large $D$ and Large $K$):**
   - As dimensionality and cluster counts grow ($D \ge 16, K \ge 64$ and especially $D=128, K=256$), **V4 (Tiled MatMul GEMM)** completely outclasses memory-bound reduction kernels.
   - At $(N=10^5, D=128, K=256)$, V4 completes 20 iterations in **13.15 ms on RTX 4090**, **28.03 ms on A100**, and **85.24 ms on T4**. The RTX 4090 achieves a **2.13x speedup over the A100** here due to Ada Lovelace's superior clock frequency (~2.52 GHz boost vs. ~1.41 GHz) and FP32 arithmetic density (82.6 TFLOPS vs 19.5 TFLOPS FP32).
3. **V2 Coalesced Memory Tuning on Turing (T4):**
   - On the compute-constrained Tesla T4, **V2 (Coalesced SoA + Constant Memory)** is the overall winner for moderate cluster counts at $D=16$ (e.g. $K=64$ at 21.80 ms, $K=256$ at 44.56 ms), beating both V3 (75.68 ms) and V4 (48.54 ms).
4. **Small-$N$ Latency ($N=10^4$):**
   - At small $N=10^4$, **V5** records the lowest `kernel_ms` (**0.57 ms on RTX 4090**, **0.99 ms on A100**), though because $N=10^4 < 32{,}768$ uses only a single chunk/stream, this edge reflects `cudaMemsetAsync` sitting outside V5's kernel timer; end-to-end (`e2e_ms`), **V3** leads (**0.92 ms vs. 1.96 ms** on RTX 4090).
5. **The Constant Memory Boundary ($K=512$ vs $K=513$ at $D=32$):**
   - At $D=32, K=512$, the centroid table is exactly $32 \times 512 \times 4 = 65,536$ bytes (64 KB). Both RTX 4090 and A100 exhibit a sharp per-iteration latency increase (+25.4% and +25.5%) when stepping to $K=513$ ($65,664$ bytes) due to falling back from `__constant__` cache to `__ldg` global reads. V4 is immune to this cliff because it tiles centroids through shared memory.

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

## 3. Full Empirical Results: V0–V5 on NVIDIA GeForce RTX 4090

All times report GPU **kernel execution time** in milliseconds (mean over 5 timed benchmark runs following warmup, 50 max Lloyd iterations). Speedup is evaluated relative to single-threaded CPU baseline V0 running on the host AMD Ryzen 5 7600X CPU. Every number traces directly to a verified JSON file in `results/rtx4090/`.

| Regime $(N, D, K)$ | V0 (CPU) [ms] | V1 [ms] | V2 [ms] | V3 [ms] | V4 [ms] | V5 [ms] | Fastest Version | Peak Speedup vs V0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(10000, 16, 8)` | 7.30 | 1.36 | 1.30 | 0.63 | 0.74 | 0.57 | **V5** | **12.7x** |
| `(100000, 16, 8)` | 166.65 | 24.72 | 19.54 | 3.41 | 4.24 | 5.69 | **V3** | **48.9x** |
| `(1000000, 16, 8)` | 1670.27 | 199.20 | 196.05 | 20.28 | 27.67 | 40.77 | **V3** | **82.3x** |
| `(10000000, 16, 8)` | 16722.79 | 2301.14 | 2294.47 | 167.22 | 250.83 | 407.20 | **V3** | **100.0x** |
| `(100000, 16, 64)` | 1187.03 | 15.72 | 8.68 | 5.89 | 5.51 | 11.46 | **V4** | **215.4x** |
| `(100000, 16, 256)` | 3413.61 | 31.98 | 7.79 | 13.17 | 5.36 | 14.98 | **V4** | **637.2x** |
| `(100000, 128, 8)` | 2201.39 | 65.03 | 54.03 | 23.29 | 24.69 | 34.64 | **V3** | **94.5x** |
| `(100000, 128, 64)` | 14350.65 | 162.91 | 46.66 | 70.04 | 38.38 | 87.49 | **V4** | **373.9x** |
| `(100000, 128, 256)` | 25882.51 | 277.18 | 60.50 | 60.69 | 13.15 | 67.62 | **V4** | **1967.7x** |
| `(1000000, 16, 64)` | 11889.42 | 90.76 | 59.75 | 37.94 | 37.73 | 79.83 | **V4** | **315.1x** |
| `(1000000, 16, 256)` | 47030.00 | 334.60 | 63.89 | 116.66 | 52.90 | 135.51 | **V4** | **889.0x** |
| `(1000000, 128, 8)` | 22062.55 | 806.62 | 667.00 | 180.96 | 194.26 | 254.92 | **V3** | **121.9x** |
| `(1000000, 128, 64)` | 159315.02 | 1363.21 | 732.71 | 574.96 | 334.23 | 644.53 | **V4** | **476.7x** |
| `(100000, 32, 512)` | 11585.73 | 170.09 | 18.62 | 18.55 | 7.13 | 35.24 | **V4** | **1625.6x** |
| `(100000, 32, 513)` | 13868.71 | 203.45 | 28.03 | 27.92 | 9.13 | 43.26 | **V4** | **1518.2x** |
| `(1000000, 32, 16)` | 7486.50 | 187.01 | 161.48 | 51.12 | 57.75 | 84.80 | **V3** | **146.4x** |

---

## 4. Multi-Architecture Performance Comparison (RTX 4090 vs A100 vs T4)

The table below lists the winning kernel version and kernel execution time [ms] for each GPU microarchitecture across all 16 regimes:

| Regime $(N, D, K)$ | V0 CPU [ms] | RTX 4090 Winner | A100-SXM4 Winner | Tesla T4 Winner | Fastest Device Overall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `(10000, 16, 8)` | 7.30 | V5 (0.57 ms) | V5 (0.99 ms) | V3 (1.32 ms) | **RTX 4090** |
| `(100000, 16, 8)` | 166.65 | V3 (3.41 ms) | V3 (2.85 ms) | V3 (15.70 ms) | **A100-SXM4** |
| `(1000000, 16, 8)` | 1670.27 | V3 (20.28 ms) | V3 (15.20 ms) | V3 (114.27 ms) | **A100-SXM4** |
| `(10000000, 16, 8)` | 16722.79 | V3 (167.22 ms) | V3 (136.13 ms) | V3 (1188.65 ms) | **A100-SXM4** |
| `(100000, 16, 64)` | 1187.03 | V4 (5.51 ms) | V4 (7.90 ms) | V2 (21.80 ms) | **RTX 4090** |
| `(100000, 16, 256)` | 3413.61 | V4 (5.36 ms) | V4 (11.14 ms) | V2 (44.56 ms) | **RTX 4090** |
| `(100000, 128, 8)` | 2201.39 | V3 (23.29 ms) | V4 (29.18 ms) | V4 (139.17 ms) | **RTX 4090** |
| `(100000, 128, 64)` | 14350.65 | V4 (38.38 ms) | V4 (49.71 ms) | V4 (83.44 ms) | **RTX 4090** |
| `(100000, 128, 256)` | 25882.51 | V4 (13.15 ms) | V4 (28.03 ms) | V4 (85.24 ms) | **RTX 4090** |
| `(1000000, 16, 64)` | 11889.42 | V4 (37.73 ms) | V3 (57.26 ms) | V2 (179.34 ms) | **RTX 4090** |
| `(1000000, 16, 256)` | 47030.00 | V4 (52.90 ms) | V4 (113.81 ms) | V4 (538.31 ms) | **RTX 4090** |
| `(1000000, 128, 8)` | 22062.55 | V3 (180.96 ms) | V4 (206.79 ms) | V3 (1155.88 ms) | **RTX 4090** |
| `(1000000, 128, 64)` | 159315.02 | V4 (334.23 ms) | V4 (452.02 ms) | V4 (1022.33 ms) | **RTX 4090** |
| `(100000, 32, 512)` | 11585.73 | V4 (7.13 ms) | V4 (18.96 ms) | V4 (55.36 ms) | **RTX 4090** |
| `(100000, 32, 513)` | 13868.71 | V4 (9.13 ms) | V4 (23.50 ms) | V4 (59.15 ms) | **RTX 4090** |
| `(1000000, 32, 16)` | 7486.50 | V3 (51.12 ms) | V3 (47.56 ms) | V3 (312.90 ms) | **A100-SXM4** |

> [!NOTE]
> **Host CPU Normalization Caveat:** While speedups on the Slurm RTX 4090 are evaluated relative to an AMD Ryzen 5 7600X host CPU (`16,722.79 ms` at $N=10^7$), Google Colab instances run on virtualized Intel Xeon CPUs @ 2.20GHz (`63,811.48 ms` at $N=10^7$ — ~3.8x slower). Therefore, relative speedup multipliers across different host environments must not be directly compared as pure GPU throughput ratios.

---

## 5. Architectural Analysis

### A. Memory-Bound Streaming: A100 (HBM2e) vs. RTX 4090 (GDDR6X)
In low $(D, K)$ configurations where arithmetic intensity is low and the kernel is bounded by DRAM reads of the $N \times D$ coordinates:
- At $N=10^7, D=16, K=8$, **A100-SXM4 clocks 136.13 ms**, while **RTX 4090 clocks 167.22 ms**.
- The A100 achieves an 18.6% speed advantage because its 4-stack HBM2e subsystem sustains ~1,555 GB/s of aggregate memory bandwidth, surpassing the 1,008 GB/s 384-bit GDDR6X bus of the RTX 4090.

### B. Compute-Bound Dense Arithmetic: RTX 4090 vs. A100
In high $(D, K)$ configurations (e.g. $D=128, K=256$), the algorithm becomes compute-bound (performing 32,768 FLOPs per point per iteration):
- **RTX 4090** clocks **13.15 ms** on V4.
- **A100-SXM4** clocks **28.03 ms** on V4.
- **Tesla T4** clocks **85.24 ms** on V4.
- The RTX 4090 outperforms the A100 by **2.13x** on compute-bound GEMM. Ada Lovelace's clock frequency (~2.52 GHz boost vs. ~1.41 GHz on A100) and higher single-precision floating point throughput (82.6 TFLOPS FP32 vs. 19.5 TFLOPS FP32 on A100) deliver substantially higher arithmetic throughput.

### C. The Constant Memory Cliff: Per-Iteration Analysis
At $D=32$, stepping from $K=512$ ($65,536$ bytes) to $K=513$ ($65,664$ bytes) exceeds the 64 KB `__constant__` cache capacity:
- $K=512$ converges in 25 iterations; $K=513$ converges in 30 iterations.
- **RTX 4090 (V2):** 
  - $K=512$: $18.62$ ms / 25 iters = **0.745 ms/iter**
  - $K=513$: $28.03$ ms / 30 iters = **0.934 ms/iter** (**+25.4% per-iteration penalty**)
- **A100-SXM4 (V2):**
  - $K=512$: $28.66$ ms / 25 iters = **1.147 ms/iter**
  - $K=513$: $43.15$ ms / 30 iters = **1.439 ms/iter** (**+25.5% per-iteration penalty**)
- **Tesla T4 (V2):**
  - $K=512$: $333.22$ ms / 25 iters = **13.33 ms/iter**
  - $K=513$: $233.87$ ms / 30 iters = **7.80 ms/iter** (**-41.5% per-iteration latency**, where `ncu` shows `__ldg` achieves a 96.19% L2 hit rate vs. 50.72% / 61.10% DRAM-bound under `__constant__`).
- **V4 GEMM Immunity:** V4 stages centroid sub-tiles into `__shared__` memory buffers rather than holding the entire set in `__constant__` memory, sidestepping the cliff across all architectures ($7.13$ ms vs $9.13$ ms on 4090; $18.96$ ms vs $23.50$ ms on A100).

---

## 6. Generated Figures

Publication-ready IEEE figures generated via `scripts/plot_results.py` are committed in `results/figures/` (RTX 4090) and partitioned subdirectories `results/figures/a100/` and `results/figures/t4/`:
1. `runtime_scaling.{pdf,png}`: Multi-point log-log scaling curves over $N \in [10^4, 10^7]$ at $(D=16, K=8)$.
2. `speedup_vs_v0.{pdf,png}`: Speedup over single-threaded CPU baseline across $N \in [10^4, 10^7]$.
3. `regime_crossover.{pdf,png}`: 2D heatmap grid displaying the winning kernel version across the $3 \times 5$ $(D, K)$ design space.
4. `kernel_vs_e2e.{pdf,png}`: Kernel computation vs. PCIe transfer overhead breakdown at $N=10^6, D=16, K=8$.
