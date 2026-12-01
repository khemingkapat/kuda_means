# Presentation Kit: `kuda_means` — The Evolution of K-Means Through GPU Optimization

> **Course:** CPE 393 — GPU Programming (KMUTT)  
> **Audience:** Course professors and classmates  
> **Time Budget:** **~10 minutes speaking** (15-minute hard cap → 5-minute buffer for transitions, human error, and Q&A)  
> **Note for Slide Designer (Kritipoom):** This document is a self-contained **content & asset pack** following the chronological flow of [docs/report/main.tex](./report/main.tex). The ~12 main + 3 reference/questionable-point sections below are **flexible starting points—feel free to merge, split, or restyle slides** however best fits your aesthetic! Every number, code excerpt, and terminal line here is verified directly against committed `src/`, `results/`, and `profiles/` files.

---

## Quick Asset Index (All Committed Figures)

All 4 chart types are already generated in **both `.png` and `.pdf`** for **all 3 GPUs**:

| Chart | RTX 4090 (Primary) | A100-SXM4 | Tesla T4 |
| :--- | :--- | :--- | :--- |
| **Runtime Scaling ($N=10^4..10^7$)** *(bonus, not in report)* | `results/figures/rtx4090/runtime_scaling.png` | `results/figures/a100/runtime_scaling.png` | `results/figures/t4/runtime_scaling.png` |
| **Speedup vs. V0 ($N=10^4..10^7$)** | `results/figures/rtx4090/speedup_vs_v0.png` | `results/figures/a100/speedup_vs_v0.png` | `results/figures/t4/speedup_vs_v0.png` |
| **Kernel vs. PCIe Overhead** | `results/figures/rtx4090/kernel_vs_e2e.png` | `results/figures/a100/kernel_vs_e2e.png` | `results/figures/t4/kernel_vs_e2e.png` |
| **Regime Crossover Heatmap** | `results/figures/rtx4090/regime_crossover.png` | `results/figures/a100/regime_crossover.png` | `results/figures/t4/regime_crossover.png` |

**Regenerate via script (optional):**
```bash
uv run python scripts/plot_results.py results/rtx4090/ --gpu "NVIDIA GeForce RTX 4090" --d 16 --k 8 --out results/figures/rtx4090/
uv run python scripts/plot_results.py results/a100/    --gpu "NVIDIA A100-SXM4-40GB"   --d 16 --k 8 --out results/figures/a100/
uv run python scripts/plot_results.py results/t4/      --gpu "Tesla T4"                --d 16 --k 8 --out results/figures/t4/
```
*(Exact raw data tables are also included under each slide below if you prefer to re-plot charts natively in PowerPoint / Canva / Figma to match your slide palette.)*

---

## Timing & Speaker Run-of-Show (~10.0 min Total)

| Part | Speaker (README Role) | Slides | Target Time | Core Responsibility |
| :---: | :--- | :---: | :---: | :--- |
| **1** | **Khem Ingkapat** | Slides 1–4 | **~3.0 min** | Hook, Evolution & Rules, V0→V1→V2 (AoS→SoA & 64 KB constant-memory reversal) |
| **2** | **Patrik Stamm** | Slides 5–8 | **~3.5 min** | V3 Privatization & limits, V4 Tiled GEMM (`1967.7×`), small-$K$ overhead & Top-2 cancellation fix |
| **3** | **Thanchoti Chanpetch** | Slide 9 | **~1.5 min** | V5 Multi-stream out-of-core streaming, `nsys` PCIe re-streaming trade-off & 1982 global barrier |
| **4** | **Kritipoom Chanla** | Slides 10–12 | **~2.0 min** | 3-GPU Cross-Architecture comparison, `Auto-Lloyd` synthesis, Future Streaming-EMA & Wrap-up |
| — | **All Team** | Reference A–C | **5.0 min buffer** | Transitions, live buffer, and discussion of questionable points |

---

## PART 1 — Khem Ingkapat (~3.0 min): Framing & V0 → V2

### Slide 1 — Title & The Core Paradox (~35 sec)
- **Title:** *The Evolution of K-Means Clustering Through GPU Optimization*
- **Subtitle:** *A Profiling-Guided Study from 1982 Batch Loops to Multi-Architecture CUDA Kernels (V0–V5)*
- **Team:** Khem Ingkapat · Thanchoti Chanpetch · Patrik Stamm · Kritipoom Chanla (CPE 393, KMUTT)
- **Key Points (Hook):**
  - **The Paradox:** K-Means assignment is embarrassingly parallel across $N$ points, yet naive GPU K-Means stalls **95.7%** of the time!
  - **Why?** Two opposing bottlenecks: (1) centroid updates collide millions of threads onto $K$ shared sums; (2) small-$K$ assignment has low arithmetic intensity ($\approx \frac{3K}{4}$ FLOP/byte).
  - **Headline numbers (RTX 4090):** Up to **`100.0×`** over CPU at $N=10^7$ (V3) and **`1,967.7×`** at $(D,K)=(128,256)$ (V4) — yet **no single kernel wins everywhere**.
- *Speaker cue:* Keep Slide 1 punchy—pose the paradox ("easy to parallelize, surprisingly hard to optimize") and flash the headline numbers so the room is hooked immediately.

---

### Slide 2 — Two Evolutionary Branches & Controlled Design Space (~45 sec)
- **Key Points:**
  - **1967 (MacQueen)** online K-Means: updates per point → strictly sequential, GPU-hostile.
  - **1982 (Lloyd)** batch K-Means: global barrier after all $N$ points → embarrassingly parallel assignment, spawns two branches:
    1. *Algorithmic Branch* (`k-means++`, Mini-Batch, `e-means`): faster convergence, alters exact Lloyd trajectory.
    2. *Systems Branch* (Kruliš & Kratochvíl SoA/privatization, FAISS GEMM): keeps exact Lloyd math, optimizes silicon execution.
  - **Controlled Rules (V0–V5):** Identical Gaussian blobs (`seed=42`), Forgy seeding, `double` centroid sums, empty-cluster retention, stopping rule $\max_k \|\Delta \mathbf{c}_k\|^2 < 10^{-8}$ (max 50 iters), verified against V0 CPU.

**Data Table (Degrees of Freedom — Table I):**

| Parameter Group | Knobs | Role in `kuda_means` |
| :--- | :--- | :--- |
| **1. Workload (Given)** | $N, D, K$, origin offset, $\varepsilon, T_{\max}$ | Dictates $4ND$ VRAM, $\frac{3K}{4}$ FLOP/B, $4KD$ const, $8KD+4K$ smem |
| **2. Algorithmic (Locked)** | Seeding, batch barrier, exactness | Frozen to exact 1982 Lloyd across V0–V5 |
| **3. GPU Execution (Tuned)** | Layout, cache, reduction, GEMM, streams | Varied step-by-step across V1 → V5 |

- *Optional visual suggestion:* A simple 2-branch fork diagram from 1982 Lloyd + the compact 3-row table above.

---

### Slide 3 — V0 (CPU) → V1 (Naive GPU): Exposing the First Two Walls (~45 sec)
- **Key Points:**
  - **V1 design:** 1 thread per point over row-major AoS ($N \times D$), global `atomicAdd` for counts + $D$ coordinates.
  - **Nsight Compute (`ncu`, Tesla T4, $N=10^6, D=32, K=16$) exposed two fatal flaws:**
    1. **84% wasted DRAM sectors:** 32 threads in a warp stride by $4D = 128\text{ B}$ (L1/TEX saturated at `98.75%`).
    2. **95.7% LG Queue Stalls:** 33M global `atomicAdd`s hit just 528 addresses → SM compute sits idle at **`5.67%`**.

**Crucial Code Snippet (`src/v1_naive/kmeans_v1.cu`, lines 24–47):**
```cpp
// AoS stride: adjacent warp threads read 4*D bytes apart (uncoalesced!)
const float *pt = points + static_cast<size_t>(idx) * d_sz;
// ... find best_k across K centroids ...
atomicAdd(&counts[best_k], 1);
for (int j = 0; j < d; ++j)
    atomicAdd(&sum_row[j], static_cast<double>(pt[j])); // 33M global atomics/iter!
```
- *Speaker cue:* Emphasize *why* AoS hurts a GPU even though CPUs love it: 1 warp = 32 points stepping through coordinate `j` together.

---

### Slide 4 — V1 → V2 (Memory Tuning): Coalesced SoA & The 64 KB Constant-Memory Reversal (~55 sec)
- **Key Points:**
  - **Two changes in V2:** (1) Transpose points to **SoA ($D \times N$)** so 32 warp threads read 32 contiguous floats; (2) cache centroids in **`__constant__` (64 KB)** with an **`__ldg` fallback** when $KD > 16{,}384$.
  - **Result on T4 ($10^6, 32, 16$):** Wasted sectors drop **`84% → 6%`** → **`3.07×` speedup** (`983.9 → 320.2 ms`), **but** faster reads pump global atomics into L2 faster (`6.32% → 37.15%` L2) leaving `73.1%` LG stalls.
  - **Surprise Hardware Reversal ($D=32, K=512 \to 513$ across 64 KB):** Falling back to `__ldg` slows RTX 4090 and A100 by **+25.4% / +25.5%** per iter, **yet speeds up Tesla T4 by `1.71×–2.24×`** (`ncu`: `__ldg` hits L2 at `96.19%` vs. `50.72%` under `__constant__`).

**Crucial Code Snippet (`src/v2_memory/kmeans_v2.cu`, lines 37–43):**
```cpp
// Coalesced SoA read: warp lanes 0..31 read 32 consecutive floats
const float pt_val = points[static_cast<size_t>(j) * n + idx];
float ctr_val = (UseConstant) ? c_centroids[c_offset + j]
                              : __ldg(&d_centroids[c_offset + j]);
```

**Data Table — 64 KB Constant-Memory Step ($N=10^5, D=32$, `ms_per_iter`):**

| GPU | $K=512$ (`__constant__`, 25 iters) | $K=513$ (`__ldg`, 30 iters) | Per-Iter Change |
| :--- | :---: | :---: | :---: |
| **RTX 4090** (`sm_89`) | `0.745 ms` | `0.934 ms` | **+25.4% slower** |
| **A100-SXM4** (`sm_80`) | `1.147 ms` | `1.438 ms` | **+25.5% slower** |
| **Tesla T4** (`sm_75`) | `13.329 ms` | `7.796 ms` | **`1.71×` faster** (`2.24×` at 10 fixed iters, $N=10^6$) |

- *Handoff cue to Patrik:* *"SoA fixed our reads, but global atomics still stalled 73% of warps—Patrik will show how V3 killed atomics and how V4 turned distance into matrix math."*

---

## PART 2 — Patrik Stamm (~3.5 min): V3 Privatization & V4 Tiled GEMM

### Slide 5 — V2 → V3 (Privatized Reduction): Killing Global Atomics (~50 sec)
- **Key Points:**
  - **3-level reduction:** (1) Warp-level `__match_any_sync` + segmented `__shfl_sync` sums same-cluster lanes in registers; (2) 1 leader lane per cluster updates per-block **shared memory** (`s_sums`, `s_counts`); (3) persistent grid flushes to global memory **once per block** (**~390× fewer global atomics**).
  - **Result:** LG stalls **vanish**, L2 drops **`37.15% → 3.44%`**, SM compute jumps **`16.16% → 76.86%`**, and RTX 4090 hits **`100.0×` over V0** at $N=10^7, D=16, K=8$.

**Crucial Code Snippet (`src/v3_privatized/kmeans_v3.cu`, lines 126–140):**
```cpp
const unsigned peers = __match_any_sync(kFullMask, best_k);
const bool is_leader = lane == (__ffs(static_cast<int>(peers)) - 1);
if (valid && is_leader) atomicAdd(&s_counts[best_k], __popc(peers));
for (int j = 0; j < d; ++j) {
    const double group_sum = reduce_peers(peers, x); // segmented __shfl_sync tree
    if (valid && is_leader) atomicAdd(&s_sums[best_k * d + j], group_sum);
}
```

**Data Table — Nsight Compute Progression on Tesla T4 ($N=10^6, D=32, K=16$, Table II):**

| Metric (`profiles/v{1,2,3}_ncu.txt`) | V1 (Naive) | V2 (SoA+Const) | V3 (Privatized) |
| :--- | :---: | :---: | :---: |
| Kernel time, 50 iters (ms) | `983.94` | `320.20` | **`270.53`** |
| Excessive (uncoalesced) sectors | `84%` | `6%` | `—` |
| L2 cache throughput | `6.32%` | `37.15%` | **`3.44%`** |
| SM (compute) throughput | `5.67%` | `16.16%` | **`76.86%`** |
| Top stall (`LG queue full`) | `95.7%` | `73.1%` | **removed** |

---

### Slide 6 — Where V3 Breaks: Shared-Memory Cliff & High-$K$ Inversion (~45 sec)
- **Key Points:**
  - **Wall 1 — Shared-Memory Capacity (`8KD + 4K` bytes/block):** Because sums stay in `double`, shared memory fills fast. On T4 (64 KB opt-in, $D=32$): occupancy drops `4 → 1 block/SM` by $K=128$, and at **$K=252 \to 253$** V3 spills to global atomics and slows down **`1.84×`** (`417.88 → 767.59 ms`).
  - **Wall 2 — High-$K$ Inversion (even before spilling!):** Emulated FP64 shared-memory `atomicAdd` causes **6.4-way bank conflicts**. At large $K$, 32 lanes in a warp hit distinct clusters (warp merging saves little), while V2's global atomics spread over thousands of addresses → **V2 beats V3** (`7.79` vs `13.17 ms` at $(10^5,16,256)$; `63.89` vs `116.66 ms` at $(10^6,16,256)$ on RTX 4090).

**Data Table — T4 Shared-Memory Wall (`profiles/v3_capacity_sweep_t4.txt`, $N=10^6, D=32$, 10 iters):**

| $K$ | Shared / Block | V3 Path | Blocks/SM (Occ.) | V3 `kernel_ms` | V2 `kernel_ms` | V3 vs. V2 |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| `16` | `4,160 B` | shared | 4 (100%) | `70.48` | `74.87` | `1.06×` |
| `128` | `33,280 B` | shared | 1 (25%) | `237.28` | `451.03` | `1.90×` |
| **`252`** | **`65,520 B`** | **shared** | **1 (25%)** | **`417.88`** | `769.34` | **`1.84×`** |
| **`253`** | **`65,780 B`** | **global fallback** | — | **`767.59`** | `718.12` | **`0.94×` (cliff!)** |

---

### Slide 7 — V3 → V4 (Distance as MatMul): Tiled Shared-Memory GEMM (~55 sec)
- **Key Points:**
  - **Motivation:** At $(10^5, 128, 256)$, V3's loop is **`94.55%` DRAM-bound** (`62.82 ms` under T4 `ncu`).
  - **Algebraic Expansion (FAISS):** $\|\mathbf{x}_i - \mathbf{c}_k\|^2 = \|\mathbf{x}_i\|^2 - 2(\mathbf{x}_i \cdot \mathbf{c}_k) + \|\mathbf{c}_k\|^2$ turns all pairwise dot products into **$X_{(N \times D)} \cdot C^\top_{(D \times K)}$**.
  - **Custom `64 × 64 × 16` Register-Tiled GEMM:** `16 × 16` threads, each owning a `4 × 4` register micro-tile with `float4` shared loads → every loaded float is reused **`64×`**!
  - **Fused Top-2 Argmin Epilogue:** Butterfly warp reduction (`__shfl_xor_sync`) picks the closest cluster in registers—**never writing the giant $N \times K$ distance matrix to DRAM** (avoiding `cuBLAS`'s 2-pass buffer penalty).
  - **Peak Result:** On T4 `ncu` at $(10^5, 128, 256)$: **IPC `2.18`**, `4.69 + 1.24 ms` vs. V3 `62.82 ms`. On RTX 4090: **`13.15 ms` (`1,967.7×` over V0, `4.61×` over V3)**!

**Crucial Code Snippet (`src/v4_matmul/kmeans_v4.cu`, lines 190–201):**
```cpp
#pragma unroll
for (int kk = 0; kk < kTileK; ++kk) { // kTileK = 16 dims/step
    const float4 a = *reinterpret_cast<const float4 *>(&s_x[kk][ty * 4]);
    const float4 b = *reinterpret_cast<const float4 *>(&s_c[kk][tx * 4]);
    // 2 float4 shared reads -> 16 register FMAs (4x4 micro-tile)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
}
```
- *Optional visual suggestion:* A tiny $X_{(N\times D)} \times C^\top_{(D\times K)}$ schematic highlighting the `64 × 64` block tile and one thread's `4 × 4` micro-tile.

---

### Slide 8 — V4's Two Reality Checks: Small-$K$ Overhead & Catastrophic Cancellation (~60 sec)
- **Key Points:**
  1. **Small-$K$ Overhead:** At $K=8$, V4's 64-wide centroid tile is **87.5% zero-padded**, *and* V4 runs a separate 2nd kernel to accumulate sums (on T4 at $(10^6,32,16)$: GEMM `4.02 ms` + Accumulate `11.95 ms` vs. V3's single `12.21 ms` fused pass).
  2. **FP32 Catastrophic Cancellation:** Subtracting large $\|\mathbf{x}\|^2 + \|\mathbf{c}\|^2 - 2\mathbf{x}\cdot\mathbf{c}$ loses float precision on borderline points → **54–578 assignment mismatches** per 100k points!
  3. **Adaptive Top-2 Exact Re-Rank:** Keep top-2 GEMM candidates; only re-score with exact $(\mathbf{x}-\mathbf{c})^2$ when their gap $\le 8(D+2)\varepsilon_{\text{float}}(\|\mathbf{x}\|^2 + \max\|\mathbf{c}\|^2)$. Restores **`0` mismatches** while re-scoring only **`0.04%–6.35%`** of points (`+8–19%` cost vs. `+31–155%` to re-score all).

**Verbatim Terminal Output (`profiles/v4_cancellation_t4.txt`, $N=10^5, D=128, K=64$):**
```text
== D=128 K=64 rerank=0 (Raw GEMM expansion)
[verify] status=FAIL assignment_mismatches=557 max_centroid_abs_diff=1.240911e-01

== D=128 K=64 rerank=1 (Adaptive Top-2 close-call re-rank)
[v4] exact re-rank (final assignment pass): 1446 of 100000 points (1.4460%)
[verify] status=PASS assignment_mismatches=0   max_centroid_abs_diff=0.000000e+00
```

**Crucial Code Snippet (`src/v4_matmul/kmeans_v4.cu`, lines 288–299):**
```cpp
const float scale = xnorm[p] + fmaxf(cnorm[choice], cnorm[alt]);
const float tol   = kRerankSafety * static_cast<float>(d + 2) * FLT_EPSILON * scale;
if ((second_v[i] - top_v[i]) <= tol) {
    const float e1 = exact_dist_sq(points, centroids, p, choice, n, d);
    const float e2 = exact_dist_sq(points, centroids, p, alt, n, d);
    if (ranks_before(e2, alt, e1, choice)) choice = alt;
}
```
- *Handoff cue to Thanchoti:* *"V1–V4 assume the dataset fits in GPU VRAM—Thanchoti will show what happens when we stream out-of-core in V5."*

---

## PART 3 — Thanchoti Chanpetch (~1.5 min): V5 Out-of-Core Streaming

### Slide 9 — V4 → V5 (Multi-Stream Streaming): Overcoming VRAM & Hitting Lloyd's 1982 Barrier (~90 sec)
- **Key Points:**
  - **Design:** Chunk-local SoA in **pinned host RAM** (`cudaMallocHost`), **3 non-blocking CUDA streams**, 32,768-point chunks → **constant ~12.6 MB VRAM** regardless of $N$!
  - **Correctness & Safety:** `0` assignment mismatches, **`0` errors** across `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`).
  - **What `nsys` Revealed (RTX 4090, $N=10^6, D=32, K=16$):**
    - Overlap works cleanly, **but** PCIe takes **`162 µs`/chunk** (`25.32 GB/s`, PCIe 4.0 x16 peak) while the RTX 4090 computes each chunk in **`47 µs`** (3.4× faster compute than transfer!).
    - Because **Lloyd's 1982 global barrier** requires all $N$ points before updating centroids, V5 re-streams the entire dataset over PCIe every iteration (`2,816 MB` in 10 iters; **69.2% PCIe overhead** at $(10^6,16,8)$) → `260.3 ms` e2e vs. V3's `58.6 ms` (`4.44×` slower when data fits in VRAM).
  - **Takeaway:** V5 is strictly an **out-of-core necessity** when $4ND > \text{VRAM}$.

**Crucial Code Snippet (`src/v5_streaming/kmeans_v5.cu`, lines 420–433):**
```cpp
for (size_t c = 0; c < plan.num_chunks; ++c) {
    const int slot = c % plan.active_streams; // 3-stream ring buffer
    cudaMemcpyAsync(buf.chunk_points[slot], h_points_pinned + start * d,
                    pts_bytes, cudaMemcpyHostToDevice, streams[slot]);
    launch_accumulate_chunk(plan, buf, slot, len, cfg, streams[slot]);
}
```

**Figure Asset:** `results/figures/rtx4090/kernel_vs_e2e.png`

**Underlying Data Table — Kernel vs. Host/PCIe Overhead (RTX 4090, $N=10^6, D=16, K=8$):**

| Stage | `kernel_ms` | Host / PCIe Overhead | `e2e_ms` | Overhead Share |
| :--- | :---: | :---: | :---: | :---: |
| V1 | `199.20 ms` | `4.75 ms` | `203.95 ms` | `2.3%` |
| V2 | `196.05 ms` | `4.60 ms` | `200.66 ms` | `2.3%` |
| **V3** | **`20.28 ms`** | `4.69 ms` | **`24.97 ms`** | `18.8%` |
| V4 | `27.67 ms` | `4.44 ms` | `32.11 ms` | `13.8%` |
| **V5** | `40.77 ms` | **`91.78 ms`** | **`132.55 ms`** | **`69.2%`** |

- *Handoff cue to Kritipoom:* *"With all five kernels built and profiled, Kritipoom will compare them across three GPU architectures and synthesize our `Auto-Lloyd` solution."*

---

## PART 4 — Kritipoom Chanla (~2.0 min): 3-GPU Regimes, `Auto-Lloyd` & Wrap-Up

### Slide 10 — Scaling & 3-GPU Cross-Architecture Showdown (~50 sec)
- **Key Points (288 verified JSON benchmarks across RTX 4090, A100-SXM4, Tesla T4):**
  1. **Bandwidth-bound ($N=10^7, D=16, K=8$, V3):** **A100 beats RTX 4090** (`136.13 ms` vs. `167.22 ms` vs. T4 `1,188.65 ms`) thanks to HBM2e (`1,555 GB/s` vs. GDDR6X `1,008 GB/s`).
  2. **Compute-bound ($N=10^5, D=128, K=256$, V4):** **RTX 4090 beats A100 by `2.13×`** (`13.15 ms` vs. `28.03 ms` vs. T4 `85.24 ms`) thanks to Ada's clock & FP32 density.
  3. **Hardware shifts the winning kernel:** At $(10^5, 16, 64)$ and $(10^5, 16, 256)$, **V2 wins on T4** (`21.80` / `44.56 ms`), while **V4 wins on RTX 4090 & A100**!
- *Q&A reminder:* Never compare `(speedup×)` across GPUs directly (RTX 4090's V0 ran on Ryzen 5 7600X vs. slower Colab Xeon for A100/T4) — compare **raw `kernel_ms`** and **winning stage**!

**Figure Assets:**
- Scaling: `results/figures/rtx4090/speedup_vs_v0.png` *(or `runtime_scaling.png`)*
- 3-GPU Triptych: `results/figures/rtx4090/regime_crossover.png`, `results/figures/a100/regime_crossover.png`, `results/figures/t4/regime_crossover.png`

**Underlying Data Table — RTX 4090 Scaling ($D=16, K=8$, `kernel_ms` & Kernel Speedup vs. V0):**

| $N$ | V0 (CPU) | V1 | V2 | **V3** | V4 | V5 (`kernel` / `e2e`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $10^4$ | `7.30 ms` | `1.36` (`5.4×`) | `1.30` (`5.6×`) | **`0.63`** (`11.5×`; e2e `0.92`) | `0.74` (`9.9×`) | `0.57`\* / `1.96` |
| $10^5$ | `166.65 ms` | `24.72` (`6.7×`) | `19.54` (`8.5×`) | **`3.41`** (`48.9×`) | `4.24` (`39.3×`) | `5.69` / `16.05` |
| $10^6$ | `1,670.27 ms` | `199.20` (`8.4×`) | `196.05` (`8.5×`) | **`20.28`** (`82.3×`) | `27.67` (`60.4×`) | `40.77` / `132.55` |
| $10^7$ | `16,722.79 ms` | `2,301.14` (`7.3×`) | `2,294.47` (`7.3×`) | **`167.22`** (**`100.0×`**) | `250.83` (`66.7×`) | `407.20` / `1,311.64` |

*\*At $N=10^4$, V5 uses 1 chunk/1 stream; its 0.06 ms `kernel_ms` edge is solely from `cudaMemsetAsync` sitting outside V5's timer (V3 is 2.1× faster end-to-end).*

**Underlying Data Table — 3-GPU Crossover Winners ($N=10^5$, `kernel_ms`):**

| $(D, K)$ | RTX 4090 Winner | A100-SXM4 Winner | Tesla T4 Winner |
| :---: | :---: | :---: | :---: |
| `(16, 8)` | **V3** (`3.41 ms`) | **V3** (`2.85 ms`) | **V3** (`15.70 ms`) |
| `(16, 64)` | **V4** (`5.51 ms`) | **V4** (`7.90 ms`) | **V2** (`21.80 ms`) |
| `(16, 256)` | **V4** (`5.36 ms`) | **V4** (`11.14 ms`) | **V2** (`44.56 ms`) |
| `(32, 512)` | **V4** (`7.13 ms`) | **V4** (`18.96 ms`) | **V4** (`55.36 ms`) |
| `(32, 513)` | **V4** (`9.13 ms`) | **V4** (`23.50 ms`) | **V4** (`59.15 ms`) |
| `(128, 8)` | **V3** (`23.29 ms`) | **V4** (`29.18 ms`) | **V4** (`139.17 ms`) |
| `(128, 64)` | **V4** (`38.38 ms`) | **V4** (`49.71 ms`) | **V4** (`83.44 ms`) |
| `(128, 256)` | **V4** (`13.15 ms`) | **V4** (`28.03 ms`) | **V4** (`85.24 ms`) |

---

### Slide 11 — Proposed Synthesis: `Auto-Lloyd` & Out-of-Core Re-Convergence (~40 sec)
- **Key Points:**
  - **Part 1 — `Auto-Lloyd` (Proposed Pre-Loop Dispatcher):** Queries $(N, D, K)$ and `cudaDeviceProp` before iteration 0:
    1. **Residency Gate:** $4ND > \text{VRAM} \implies$ **V5**
    2. **Compute-Bound Gate:** $K \ge 64$ on Ada/Ampere (or $D \ge 32, K \ge 64$ on Turing) $\implies$ **V4 + Top-2 Re-rank**
    3. **Privatization Gate:** $K < 64$ and $8KD + 4K \le S_{\max}/2$ ($\ge 2$ blocks/SM) $\implies$ **V3**
    4. **Fallback:** **V2** (`__constant__` on Ada/Ampere if $KD \le 16{,}384$; **`__ldg` on Turing** to avoid T4's `1.71×–2.24×` penalty)
  - **Impact on RTX 4090:** Avoids worst-case single-kernel penalties of **`4.61×`** (always-V3), **`1.50×`** (always-V4), and **`13.7×`** (always-V2).
  - **Part 2 — Future Work (Streaming-EMA):** To beat V5's 69% PCIe overhead out-of-core, keep V5's 3-stream chunking + V3/V4 per chunk, relax Lloyd's global barrier during warm-up with per-chunk EMA updates (Mini-Batch / `e-means`), and finish with **1 exact V4 pass**.
- *Q&A reminder:* Explicitly present `Auto-Lloyd` as a **proposed runtime dispatch policy** synthesized from our sweep (not a compiled `--version auto` flag).

---

### Slide 12 — Verification, Honest Limitations & Key Takeaways (~30 sec)
- **Verification Proof (Verbatim `profiles/v5_*check_rtx4090.txt`):**
```text
[verify] status=PASS assignment_mismatches=0 max_centroid_abs_diff=0.000000e+00 sse_rel_diff=0.000000e+00
========= ERROR SUMMARY: 0 errors                                        (memcheck & synccheck)
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)  (racecheck)
```
- **Honest Limitations:** Synthetic Gaussian blobs; steady-state `e2e_ms` excludes one-time host AoS→SoA transpose; RTX 4090 JSONs trace to PR #45 (`git_commit: unknown` due to cluster sync without `.git/`).
- **3 Takeaways to Leave With the Room:**
  1. **Profile before optimizing:** Every stage (V1→V5) exposed a non-obvious wall (`ncu`/`nsys` prevented blind guesses).
  2. **Specialization beats one-size-fits-all:** V3 owns small-$K$ (`100.0×`), V4 owns large-$(D,K)$ (`1,967.7×`), V2 can win on edge GPUs, V5 enables out-of-core.
  3. **Hardware eventually meets algorithm:** Past VRAM limits, Lloyd's 1982 global barrier—not CUDA syntax—becomes the wall.

---

## QUESTIONABLE POINTS & REFERENCE TABLES

### Reference A — FMA Contraction Proof (4 Large-$N$ Regimes with Identical Mismatches)
- **Point:** Four $N \ge 10^6$ regimes show small non-zero assignment mismatches against V0 CPU, requiring centroid tolerance `5e-2` instead of `1e-3`.
- **Explanation:** On all 4 regimes, **every** GPU kernel (V1–V5) across **all 3 GPUs** produces the **exact same** mismatch counts (`157`, `2384`, `1291`, `304`) and **exact same** `max_centroid_abs_diff` (up to `0.037`), with `sse_rel_diff < 1e-8`. `nvcc` contracts `dist_sq += diff * diff` into a single-rounding FMA (`-fmad=true`), while `g++` rounds multiply and add separately.
- **Verification (`profiles/v3_capacity_sweep_t4.txt`, $N=10^6, D=32, K=128$):**
  - Default `-fmad=true`: V1, V2, V3 all have `56` identical mismatches.
  - Recompiled with `nvcc -fmad=false`: **`0` mismatches** and V0's exact SSE (`181643979.2185`), at virtually identical speed (`233.94` vs. `237.28 ms`).

---

### Reference B — Full 16-Regime RTX 4090 Table (`results/rtx4090/*.json`, `kernel_ms`)

| $(N, D, K)$ | V0 (CPU) | V1 | V2 | V3 | V4 | V5 | Fastest | Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `(10^4, 16, 8)` | `7.3` | `1.36` | `1.30` | `0.63` | `0.74` | **`0.57`**\* | V5\* (V3 e2e) | `12.7×` |
| `(10^5, 16, 8)` | `166.7` | `24.72` | `19.54` | **`3.41`** | `4.24` | `5.69` | V3 | `48.9×` |
| `(10^6, 16, 8)` | `1670.3` | `199.20` | `196.05` | **`20.28`** | `27.67` | `40.77` | V3 | `82.3×` |
| `(10^7, 16, 8)` | `16722.8` | `2301.14` | `2294.47` | **`167.22`** | `250.83` | `407.20` | V3 | **`100.0×`** |
| `(10^5, 16, 64)` | `1187.0` | `15.72` | `8.68` | `5.89` | **`5.51`** | `11.46` | V4 | `215.4×` |
| `(10^5, 16, 256)` | `3413.6` | `31.98` | `7.79` | `13.17` | **`5.36`** | `14.98` | V4 | `637.2×` |
| `(10^5, 128, 8)` | `2201.4` | `65.03` | `54.03` | **`23.29`** | `24.69` | `34.64` | V3 | `94.5×` |
| `(10^5, 128, 64)` | `14350.7` | `162.91` | `46.66` | `70.04` | **`38.38`** | `87.49` | V4 | `373.9×` |
| `(10^5, 128, 256)` | `25882.5` | `277.18` | `60.50` | `60.69` | **`13.15`** | `67.62` | V4 | **`1967.7×`** |
| `(10^6, 16, 64)` | `11889.4` | `90.76` | `59.75` | `37.94` | **`37.73`** | `79.83` | V4 | `315.1×` |
| `(10^6, 16, 256)` | `47030.0` | `334.60` | `63.89` | `116.66` | **`52.90`** | `135.51` | V4 | `889.0×` |
| `(10^6, 128, 8)` | `22062.5` | `806.62` | `667.00` | **`180.96`** | `194.26` | `254.92` | V3 | `121.9×` |
| `(10^6, 128, 64)` | `159315.0` | `1363.21` | `732.71` | `574.96` | **`334.23`** | `644.53` | V4 | `476.7×` |
| `(10^5, 32, 512)` | `11585.7` | `170.09` | `18.62` | `18.55` | **`7.13`** | `35.24` | V4 | `1625.6×` |
| `(10^5, 32, 513)` | `13868.7` | `203.45` | `28.03` | `27.92` | **`9.13`** | `43.26` | V4 | `1518.2×` |
| `(10^6, 32, 16)` | `7486.5` | `187.01` | `161.48` | **`51.12`** | `57.75` | `84.80` | V3 | `146.4×` |

---

### Reference C — Questionable Points & Technical Explanations

| Point | Explanation |
| :--- | :--- |
| **Custom tiled GEMM instead of `cuBLAS` / Tensor Cores in V4** | `cuBLAS` forces materializing an $N \times K$ distance matrix in global DRAM (2 extra memory passes), hurting small/medium $(K, D)$. A custom tiled GEMM fuses top-2 argmin + exact re-rank in registers with zero $N \times K$ buffer. Tensor Cores (FP16/TF32) would worsen catastrophic cancellation vs. exact FP32 Lloyd. |
| **Fixed `64 × 64 × 16` V4 tile instead of shrinking to fit $K=8$** | Shrinking `kTileN` to 8 cuts data reuse from `64×` down to `8×` (losing GEMM's advantage), and V4's 2nd accumulation pass (`11.95 ms`) alone costs almost as much as V3's entire single-pass kernel (`12.21 ms`). Meanwhile `kTileK=16` fits $D=16$ in 1 step using only 8.45 KB shared memory. |
| **Host AoS→SoA transpose excluded from `e2e_ms`** | `e2e_ms` measures steady-state H2D + compute + D2H assuming SoA residency (consistent with `cudaMalloc` also being outside the timed loop across V1–V5). |
| **`double` shared-memory accumulators in V3 (halving $K_{\max}$ and adding bank conflicts)** | Chosen to preserve exact numerical parity with V0–V2 (`double` sums) so we isolated pure hardware effects without changing precision mid-study. |
| **V5 slower than V3 in in-VRAM benchmarks** | V5 guarantees constant ~12.6 MB VRAM regardless of $N$ with verified PCIe/compute overlap (`0` sanitizer errors). Its slower in-VRAM time quantifies a fundamental systems limit: Lloyd's 1982 global barrier forces full-dataset PCIe re-streaming every iteration, which is only paid when $4ND > \text{VRAM}$. |
| **V5 `kernel_ms` (`0.57 ms`) slightly below V3 (`0.63 ms`) at $N=10^4$** | At $N=10^4 < 32{,}768$, V5 runs a single chunk on 1 stream; the 0.06 ms `kernel_ms` difference comes from `cudaMemsetAsync` sitting outside V5's kernel timer. End-to-end, V3 is 2.1× faster (`0.92` vs. `1.96 ms`). |
| **`Auto-Lloyd` implementation status** | `Auto-Lloyd` is a **proposed runtime dispatch policy** synthesized from our 3-GPU empirical sweep, not a compiled `--version auto` flag in the binary. |
