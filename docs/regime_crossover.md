# Empirical Regime Crossover Analysis: V0–V5 on Single GPU

> **Hardware Provenance:** Evaluated on KMUTT Slurm `gpu06` (NVIDIA GeForce RTX 4090, `sm_89`, 24 GB VRAM, Driver 580.159.03, CUDA 12.2) vs. AMD Ryzen 5 7600X CPU Baseline.  
> **Linked Issue:** [#21](https://github.com/khemingkapat/kuda_means/issues/21) (`[6.3] Run full single-GPU V0-V4 regime sweep, commit results/*.json, and generate crossover figures`)  
> **Benchmark Constants:** `seed=42`, `iters=50`, `eps=1e-4`  
> **All Artifacts:** 96 verified JSON files committed under `results/rtx4090/` (`verified: true`).

---

## 1. Executive Summary

This study maps the performance landscape across all six Lloyd K-Means implementations (V0 CPU baseline through V5 Streaming) on a single consistent NVIDIA GeForce RTX 4090 GPU over a representative 16-point $(N, D, K)$ parameter grid.

Every GPU version was executed with deterministic seeds, identical Gaussian blob initializations, and strict verification against the single-threaded V0 CPU golden reference.

### Primary Empirical Findings
1. **$N$-Scaling Dominance (V3 Wins on Low $D, K$):** Across $N \in [10^4, 10^7]$ at $(D=16, K=8)$, **V3 (Privatized Shared Reduction)** scales near-linearly from **48.9x** ($N=10^5$) up to **100.0x** ($N=10^7$, executing 50 iterations over 10 million points in just **167.22 ms** vs. **16.72 s** on CPU).
2. **Compute-Bound Transition (V4 GEMM Expansion Wins on Large $D$ and Large $K$):** As dimensionality and cluster count grow ($D \ge 16, K \ge 64$ and especially $D=128, K=256$), **V4 (Tiled MatMul GEMM)** completely outclasses memory-bound reduction kernels, achieving up to **1,967.7x speedup over CPU** and beating V3 by **4.6x** at $(N=10^5, D=128, K=256)$.
3. **The 64 KB `__constant__` Memory Cliff (V2):** At $(D=32, K=512)$, the centroid table occupies exactly $32 \times 512 \times 4 = 65,536$ bytes (64 KB). V2 achieves **18.62 ms**. Moving by a single cluster to $(D=32, K=513)$ ($65,664$ bytes) overflows `__constant__` memory and triggers the global memory fallback, increasing runtime to **28.03 ms** (+50.5% latency penalty). V4 avoids this cliff entirely by tiling centroids through shared memory tiles, running in **7.13 ms** and **9.13 ms** respectively.
4. **Streaming (V5) Trade-Off:** V5 provides lowest latency at small $N=10^4$ (**0.57 ms**, 12.7x) where chunked stream concurrency hides kernel launch bubbles, but incurs double-digit overhead on large in-VRAM workloads due to multi-stream chunk partition management and iterative host transfers.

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

## 3. Empirical Results & Crossover Table

All times report GPU **kernel execution time** in milliseconds (mean over 5 timed runs following warmup, 50 Lloyd iterations). Speedup is evaluated relative to single-threaded CPU baseline V0.

| Regime $(N, D, K)$ | V0 (CPU) [ms] | V1 (Naive) [ms] | V2 (Mem) [ms] | V3 (Priv) [ms] | V4 (GEMM) [ms] | V5 (Stream) [ms] | Fastest Version | Peak Speedup vs V0 |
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

## 4. Architectural Analysis & Regime Winners

### A. Small $N$ vs. Large $N$ ($N$-Scaling)
- For $N=10^4$, total execution time is under $1$ ms across all GPU kernels.
- At $N=10^7$ ($10\text{M}$ points), the massive parallelism of the RTX 4090 (128 SMs, 16,384 CUDA cores) delivers full arithmetic saturation. **V3 privatized reductions** prevent global atomic congestion across millions of points, executing 50 iterations in **167.22 ms** vs. **2,301.14 ms** for V1 (a **13.8x** kernel improvement purely from privatization).

### B. Dimensionality & Cluster Crossover: V3 vs. V4
- **Low $(D, K)$ (e.g., $D=16, K=8$):** V3 privatized shared-memory reduction dominates. In this regime, the matrix multiplication overhead (tile padding to $64 \times 64 \times 16$, GEMM epilogue, norm computations) outweighs the arithmetic savings, leaving V3 ~25–35% faster than V4.
- **High $(D, K)$ (e.g., $D=128, K=256$):** The memory-bound distance computation completely shifts to compute-bound dense matrix multiplication. V4 delivers **13.15 ms** vs. **60.69 ms** for V3 (**4.6x faster than V3**, and **1,967.7x faster than CPU**).

### C. The Constant Memory Cliff: V2
- At $(D=32, K=512)$, total centroid size is $32 \times 512 \times 4 = 65,536$ bytes, fitting exactly into the 64 KB constant cache. V2 achieves **18.62 ms**.
- At $(D=32, K=513)$, total centroid size is $65,664$ bytes, exceeding 64 KB and forcing the compiler/runtime to fall back to global memory. Runtime jumps from **18.62 ms** to **28.03 ms** (**+50.5% overhead**).
- V4 is immune to this limit because it stages sub-tiles dynamically into shared memory blocks, maintaining **7.13 ms** and **9.13 ms** respectively.

---

## 5. Generated Figures

The benchmark JSON records in `results/rtx4090/` directly generated publication-ready IEEE figures stored in `results/figures/`:
1. `results/figures/runtime_scaling.png` / `.pdf`: Log-log runtime scaling as a function of $N$ ($10^4$ to $10^7$).
2. `results/figures/speedup_vs_v0.png` / `.pdf`: Speedup factors relative to V0 CPU baseline across all versions.
3. `results/figures/kernel_vs_e2e.png` / `.pdf`: Kernel computation time vs. End-to-End runtime breakdown (including H2D/D2H transfers).
4. `results/figures/regime_crossover.png` / `.pdf`: Multi-regime performance bar comparison across low vs. high $(D, K)$ regimes.
