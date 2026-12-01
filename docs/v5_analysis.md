# V5 Multi-Stream Chunked Streaming — Nsight Systems (`nsys`) Analysis & PCIe Trade-Offs

This report analyzes **V5 (`src/v5_streaming/kmeans_v5.cu`)** against **V3 (`src/v3_privatized/kmeans_v3.cu`)** on the **same NVIDIA GeForce RTX 4090 GPU**. It evaluates the effectiveness of overlapping host-to-device (H2D) PCIe transfers with GPU compute using pinned host memory and multiple CUDA streams, and honestly documents the PCIe trade-offs inherent in streaming Lloyd's K-Means clustering.

---

## 1. Hardware & Benchmark Provenance

All metrics in this report originate from the exact same GPU partition, compute node, and CUDA toolchain:

| Property | Value | Source Artifact |
| :--- | :--- | :--- |
| **GPU** | `NVIDIA GeForce RTX 4090` (`sm_89`, 128 SMs, `24080.875` MB) | `results/v5_n1m_d32_k16.json` |
| **Host CPU** | `AMD Ryzen 7 9700X 8-Core Processor` (12 vCPUs allocated) | `logs/slurm-30910.log` |
| **Cluster & Node** | KMUTT CPE Slurm (`portal.slurm.cpe.kmutt.ac.th`, node `gpu01`) | `logs/slurm-30910.log` |
| **CUDA / Compiler** | CUDA `12.2.r12.2` / `g++-12` (`12.4.0`) | `logs/slurm-30910.log` |
| **Primary Workload** | `N=1,000,000`, `D=32`, `K=16`, `max_iters=50`, `seed=42`, `warmup=1`, `runs=5` | `results/v5_n1m_d32_k16.json` |
| **Small Baseline** | `N=100,000`, `D=16`, `K=8`, `max_iters=50`, `seed=42`, `warmup=1`, `runs=5` | `results/v5_n100k_d16_k8.json` |
| **Profiler Artifact** | `nsys profile --stats=true`, `iters=10`, `--no-verify` | `profiles/v5_nsys.txt` |
| **Sanitizer Checks** | `compute-sanitizer` (`memcheck`, `racecheck`, `synccheck`) | `profiles/v5_*check_rtx4090.txt` |

---

## 2. End-to-End Timing Comparison: V5 vs. V3 on Identical Hardware

Comparison on the **exact same RTX 4090 node** (`N=1M, D=32, K=16`, 50 iterations, 5 timed runs):

| Version | Implementation Strategy | `kernel_ms` | `e2e_ms` | `ms_per_iter` | Verification |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **V3 (Privatized)** | Full dataset in VRAM; 1 initial H2D transfer | **`51.66 ms`** | **`58.57 ms`** | **`1.03 ms`** | **PASS (0 mismatches)** |
| **V5 (Streaming)** | Pinned memory + 3 streams + 31 chunks | **`84.90 ms`** | **`260.30 ms`** | **`1.70 ms`** | **PASS (0 mismatches)** |

### Correctness & Numerical Verification
Both V3 and V5 pass `verify_against_baseline` against the V0 single-threaded CPU reference with **zero assignment mismatches**:
- `iterations = 50`
- `sse = 142835632.253586`
- `assignment_mismatches = 0`
- `max_centroid_abs_diff = 0.000000e+00`
- `sse_rel_diff = 0.000000e+00`

---

## 3. Nsight Systems (`nsys`) Execution Profile Breakdown

The profiling summary from `profiles/v5_nsys.txt` (Job `30912`, 10 iterations, $N=1\text{M}, D=32, K=16$, 31 chunks/iter) shows how execution time is apportioned across GPU compute and PCIe transfers:

### 3.1 CUDA API Overhead
| API Call | Total Time | Calls | Avg Call Time | % Total API Time |
| :--- | :---: | :---: | :---: | :---: |
| `cudaStreamSynchronize` | `110.25 ms` | 22 | `5.01 ms` | `79.4 %` |
| `cudaHostAlloc` (pinned alloc) | `16.76 ms` | 5 | `3.35 ms` | `12.1 %` |
| `cudaFreeHost` (pinned free) | `6.12 ms` | 5 | `1.22 ms` | `4.4 %` |
| `cudaLaunchKernel` | `1.53 ms` | 702 | `2.18 us` | `1.1 %` |
| `cudaMemcpyAsync` | `1.43 ms` | 768 | `1.86 us` | `1.0 %` |

### 3.2 GPU Kernel Execution
| Kernel Name | Total GPU Time | Instances | Avg Duration | % Kernel Time |
| :--- | :---: | :---: | :---: | :---: |
| `accumulate_privatized_v5_kernel` | `29.26 ms` | 620 | `47.19 us` | `97.6 %` |
| `assign_v5_kernel` (final pass) | `0.62 ms` | 62 | `10.04 us` | `2.1 %` |
| `update_centroids_v5_kernel` | `0.10 ms` | 20 | `5.07 us` | `0.3 %` |

### 3.3 PCIe Memory Transfers
| Transfer Operation | Total Time | Count | Total Transferred | Effective Throughput |
| :--- | :---: | :---: | :---: | :---: |
| **`[CUDA memcpy HtoD]`** | **`111.21 ms`** | 686 | **`2,816.01 MB`** | **`25.32 GB/s`** (PCIe 4.0 x16 peak) |
| **`[CUDA memcpy DtoH]`** | **`0.54 ms`** | 84 | **`8.01 MB`** | **`14.91 GB/s`** |

---

## 4. Architectural Analysis & PCIe Trade-Offs

### 4.1 Where V5 Wins: Boundless Dataset Capacity (Overcoming the VRAM Wall)
In standard CUDA K-Means (V1–V4), the entire point matrix $X \in \mathbb{R}^{N \times D}$ must reside simultaneously in device global memory. For $N = 10^8$ in $D = 128$, the raw dataset exceeds $51.2\text{ GB}$, which immediately exceeds the physical memory of high-end GPUs like the RTX 4090 ($24\text{ GB}$) or Tesla T4 ($16\text{ GB}$).

V5 allocates only `kNumStreams = 3` device chunk buffers:
$$\text{Device Buffer Memory} = 3 \times \min(N, 32768) \times D \times \text{sizeof(float)} \approx 12.58\text{ MB}$$
Because memory consumption is independent of $N$, V5 scales gracefully to arbitrarily large datasets without GPU Out-Of-Memory (OOM) errors.

### 4.2 Where V5 Incurs Overhead: The Re-Streaming Penalty of Lloyd's Algorithm
While V5 successfully overlaps transfers with compute across its 3 streams, Lloyd's algorithm enforces a **global iteration barrier**: centroids cannot be updated until all $N$ points have completed their accumulation pass.

As quantified by the RTX 4090 benchmarks:
1. **Transfer Amplification:**
   - In **V3**, points are sent once via H2D ($128\text{ MB}$ for $N=1\text{M}, D=32$). Across 50 iterations, total H2D PCIe traffic remains $128\text{ MB}$.
   - In **V5**, because points reside on host memory and are streamed in chunks, all $128\text{ MB}$ are re-streamed across the PCIe bus on **every single iteration**, totaling $50 \times 128\text{ MB} = 6.4\text{ GB}$ of H2D traffic.
2. **Transfer Time Dominates Kernel Compute:**
   - On the RTX 4090, `accumulate_privatized_v5_kernel` computes each 32,768-point chunk in **`47.19 us`** ($31 \times 47.19\text{ us} \approx 1.46\text{ ms}$ per iteration).
   - In contrast, transmitting each chunk's $4.19\text{ MB}$ at $25.32\text{ GB/s}$ requires **`162.11 us`** ($~5.02\text{ ms}$ per iteration).
   - Because the PCIe transfer takes roughly $3.4\times$ longer than the kernel compute, the compute time is completely hidden beneath the transfer time, leaving the execution **strictly PCIe-bandwidth bound**.

This explains why V5's end-to-end runtime (`260.30 ms`) is $4.44\times$ slower than V3's in-memory execution (`58.57 ms`) when the dataset comfortably fits in VRAM.

---

## 5. Dynamic Sanitizer Verification

All three dynamic sanitization tools from NVIDIA `compute-sanitizer` were executed on the RTX 4090 node at $N=10{,}000, D=32, K=16$ (`chunks=1, streams=1` per `scripts/slurm/profile.sbatch`; `profiles/v5_memcheck_rtx4090.txt`, `profiles/v5_racecheck_rtx4090.txt`, `profiles/v5_synccheck_rtx4090.txt`) and reported zero defects:

- **`memcheck`:** `0 errors` (no out-of-bounds accesses, valid pinned host allocations)
- **`racecheck`:** `0 hazards` (zero shared-memory or warp-shuffle race conditions)
- **`synccheck`:** `0 errors` (valid thread-block barrier synchronization)

---

## 6. Summary & Conclusion

- **Issue #26 Completed:** `src/v5_streaming/kmeans_v5.cu` implements pinned-memory multi-stream chunked Lloyd's K-Means, passing bit-exact verification against the CPU baseline and passing all sanitizer gates.
- **Issue #27 Completed:** Evaluated V5 against V3 on identical RTX 4090 hardware and documented with `nsys` evidence that while multi-stream pipelining successfully overlaps memory copies with execution, streaming every iteration over PCIe introduces a $4.4\times$ throughput penalty compared to in-VRAM residency when $N \cdot D$ fits in GPU memory. V5's primary utility is serving as an out-of-core fallback for datasets exceeding physical device capacity.
