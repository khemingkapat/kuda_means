# kuda_means — High-Performance GPU K-Means Clustering

**CPE 393 | GPU Programming Final Project (KMUTT)**

An honest, profiling-guided investigation of GPU K-Means clustering—exposing the bottlenecks of Lloyd's original algorithm, cataloging existing algorithmic and GPU optimizations alongside their failure modes, and measuring progressive CUDA kernels (V0–V5) across $(N, D, K)$ regimes to show **where each optimization wins and where it breaks down**.

## Core Standards (Honesty & Traceability)
- **Strict Citations:** Every algorithmic and literature claim maps to a verified entry in `docs/references.bib`.
- **Verified Benchmarks:** Every reported runtime or speedup comes from a committed `results/*.json` file with `verified: true`, `git_commit`, and `HardwareProvenance` (results from different GPUs are never mixed).
- **Automated Quality Gates:** Every PR must pass CI (`make cpu`, `make test`, `clang-format`, `cppcheck`, `ruff`, `shellcheck`, JSON validation) plus GPU dynamic checks (`compute-sanitizer`, `ncu`/`nsys`) for `src/v*` kernels.

## Team Members & Contributions
Derived from merged pull requests and closed issues on GitHub (`khemingkapat/kuda_means`) as of **1 Dec 2026** (M3). PR and issue numbers link each claim to its artifacts.

| Name | Student ID | Contributions *(merged PRs → issues closed)* |
| :--- | :--- | :--- |
| Khem Ingkapat | 66070503408 | **Infrastructure & V0–V2:** V0 CPU baseline + shared harness (#1); pull-based workflow & traceability rules (#28); verified `docs/references.bib` (#29 → #3); GPU dispatch interface + V0 verification harness (#30 → #6); K-Means weakness taxonomy (#31 → #4); worktree support & GPU locking (#32); V1 naive kernel (#33 → #7); provenance-checked IEEE plotting (#34 → #19); regime-sweep `sbatch` (#35 → #20); V1 `ncu` analysis (#36 → #8); V2 SoA + `__constant__` kernel (#37 → #10); coherence audit, V5 restore & sanitizer hygiene (#44); V0–V5 regime sweep on RTX 4090, A100 and T4 with crossover analysis (#45 → #21). |
| Thanchoti Chanpetch | 66070503423 | **V5 (stretch):** pinned-memory multi-stream chunked kernel and `nsys` PCIe overlap analysis (#43 → #26, #27; epic #25). |
| Patrik Stamm | 66070503440 | **V3–V4, analyses & report:** V3 privatized shared-memory + warp-shuffle kernel (#38 → #13); V3 `ncu` analysis & shared-memory capacity wall (#39 → #14); V2 `ncu` analysis & constant-memory threshold (#40 → #11); V4 tiled-GEMM distance kernel with exact close-call re-rank (#41 → #16); V4 `ncu` analysis, regime sweep & cancellation study (#42 → #17); README contributions & clean-checkout reproducibility audit (#46); IEEE report with artifact traceability (#47 → #23, #24). |
| Kritipoom Chanla | 66070503488 | **Presentation:** project slides and final presentation. |

## Optimization Stages
1. **V0 — CPU Baseline (`src/cpu/`):** Single-threaded C++ reference implementation on a flat $N \times D$ float array.
2. **V1 — Naive GPU (`src/v1_naive/`):** One thread per point, global memory, global `atomicAdd` for centroid accumulation.
3. **V2 — Memory Tuning (`src/v2_memory/`):** Coalesced Structure-of-Arrays (SoA) point layout + centroids in `__constant__` memory.
4. **V3 — Privatized Reduction (`src/v3_privatized/`):** Per-block shared-memory accumulators + warp shuffles (one global write per block).
5. **V4 — Distance as MatMul (`src/v4_matmul/`):** Expands $\|\mathbf{x}-\mathbf{c}\|^2 = \|\mathbf{x}\|^2 - 2\mathbf{x}\cdot\mathbf{c} + \|\mathbf{c}\|^2$ using tiled shared-memory GEMM for large $D, K$.
6. **V5 (Stretch) — Streaming (`src/v5_streaming/`):** Splits datasets larger than GPU memory into chunks, overlapping PCIe H2D/D2H transfers with compute via CUDA streams and pinned host memory.

## Hardware & Software Environment
- **Primary Cluster:** KMUTT CPE Slurm (any available GPU partition; `.sbatch` auto-detects `ARCH=sm_XX`, CUDA 12.2, `g++-12`).
- **Manual Fallback GPU:** Google Colab (`Tesla T4`, `sm_75`) when Slurm GPU nodes are unavailable.
- **Local DevShell:** Nix Flakes (`nix develop`) providing `gcc`, `make`, `cmake`, `clangd`, `clang-format`, `uv`, `python3`, Slurm & Colab helpers.
- **Provenance Rule:** Every benchmark JSON record logs `gpu_name`, `compute_cap`, `sm_count`, `global_mem_mb`, and `cuda_version`. Results from different GPUs are never mixed in the same speedup comparison.

## Quick Start

### 1. Enter Development Environment
```bash
nix develop   # or automatic via direnv (.envrc)
```

### 2. Local CPU Build (No GPU Required)
```bash
make cpu
```

### 3. Run on KMUTT Slurm Cluster
One-time SSH gatekeeper setup (safe alongside `kv_bench`):
```bash
./.agents/scripts/setup_slurm_ssh.sh
```
Daily workflow:
```bash
slurm-ctl nodes             # Check sinfo / squeue first
slurm-ctl sync              # Sync code & scripts to ~/kuda_means/
slurm-ctl submit            # Submit scripts/slurm/build_and_bench.sbatch
slurm-ctl status            # Check your active jobs
slurm-ctl logs <job_id>     # Tail Slurm job log
slurm-ctl fetch <job_id>    # Pull results/, profiles/*.txt, logs/
```
Profiling with `compute-sanitizer`, Nsight Systems (`nsys`), and Nsight Compute (`ncu`):
```bash
slurm-ctl profile v1 1000000 32 16
```

### 4. Manual Fallback on Google Colab (Tesla T4, `sm_75`)
When `slurm-ctl nodes` shows no available cluster GPUs:
```bash
colab-start T4 kuda-means
colab-run-project -- --version v1 -n 100000 -d 32 -k 16
colab-stop kuda-means
```

### 5. Verification & Plotting (Python via `uv`)
```bash
uv run python scripts/plot_results.py results/ --gpu "Tesla T4" --d 16 --k 8 --out results/figures/
```
`results/` holds runs from several devices (Tesla T4, RTX 4090, CPU) and several problem sizes. The script refuses to mix GPUs or guess a size, so always pass `--gpu` and the `(D, K)` slice with `--d` / `--k` (add `--n` if several `N` match).

## Reproduce From a Clean Checkout
Tested on Linux (Ubuntu / Google Colab). Needs `g++`, `make`, `python3`; CUDA 12+ (`nvcc`) for GPU builds; [`uv`](https://docs.astral.sh/uv/) for Python tooling.

```bash
git clone https://github.com/khemingkapat/kuda_means.git && cd kuda_means

# 1. CPU baseline + unit test (same as CI)
make cpu && make test

# 2. GPU build (sm_75 = Tesla T4, sm_89 = RTX 4090)
make gpu ARCH=sm_75

# 3. Correctness vs. V0 for every GPU stage (prints [verify] status=PASS)
for v in v1 v2 v3 v4 v5; do ./bin/kuda_means_gpu --version $v -n 100000 -d 16 -k 8; done

# 4. Regenerate a result (same settings as results/v3_n100k_d16_k8.json) and compare
./bin/kuda_means_gpu --version v3 -n 100000 -d 16 -k 8 --json /tmp/v3_n100k_d16_k8.json

# 5. Python tests and figures
uv sync
uv run python -m unittest discover -s tests -p "test_*.py"
uv run python scripts/plot_results.py results/ --gpu "Tesla T4" --d 16 --k 8 --out results/figures/
```
GPU-dependent Python tests skip automatically when `bin/kuda_means_gpu` or `compute-sanitizer` is missing. Inside Jupyter / Google Colab, prefix the `uv run` commands with `MPLBACKEND=Agg`: the notebook sets `MPLBACKEND` to its inline backend, which the clean `uv` environment does not include.

### Reproducibility Audit (M3, 30 Nov 2026)
Fresh clone of `main` at commit `cd6b025` on Google Colab (`Tesla T4`, `sm_75`), following the steps above:

| Step | Result |
| :--- | :--- |
| `make cpu && make test` | Built `bin/kuda_means_cpu`; all CLI / JSON / CSV unit checks `PASS` |
| `make gpu ARCH=sm_75` | Built `bin/kuda_means_gpu` |
| V1–V5 at `N=100000, D=16, K=8` | All five `[verify] status=PASS`, `assignment_mismatches=0`, identical SSE `8388364.2639` |
| Python tests (`unittest discover`, GPU binary present) | `55` tests `OK` |
| `plot_results.py --gpu "Tesla T4" --d 16 --k 8` | Generated `runtime_scaling`, `speedup_vs_v0`, `kernel_vs_e2e`, `regime_crossover` (`.pdf` + `.png`) |
| CI on `main` (`cd6b025`) | `build-and-check`: success |

Fixes found by this audit: the plotting command needs an explicit `(D, K)` slice, and notebooks need `MPLBACKEND=Agg` (both reflected above). Tracing every report table/figure to `results/*.json` + `git_commit` is pending the report draft (#23). Profiling commands for each stage are recorded at the top of its `docs/v*_analysis.md` and in the raw logs under `profiles/`.

## Team Workflow & Pull-Based Issue Queue
We use a **pull-based GitHub Issue workflow** instead of rigid 4-way silos so no single teammate's schedule blocks the team:
1. **Single-Function Sub-Issues:** Every unit of work is a focused GitHub Sub-Issue serving **one clear function** (e.g., implement one kernel, capture one `ncu` profile, write one citation file), grouped under **Parent Issues** (`epic`) and **3 Milestones** (`M1: Foundation & Literature`, `M2: GPU Optimizations & Tooling`, `M3: Synthesis, Report & Audit`).
2. **Claim & Work:** Whenever you have time, pick an open, unblocked sub-issue from the current milestone, **assign yourself**, and create a feature branch (`feat/...`, `exp/...`, `docs/...`, `fix/...`). Never push directly to `main`.
3. **Verify & PR:** Satisfy every checkbox in the issue's Acceptance Criteria, open a Pull Request referencing `Closes #<issue_number>`, and wait for CI + human review.
- **Automated CI (`.github/workflows/ci.yml`):** Checks `make cpu`, `make test`, `clang-format`, `cppcheck`, `ruff`, `shellcheck`, and `results/*.json` validity on every PR.
- **GPU PR Checklist:** PRs modifying `src/v*` must report in the PR description: GPU model & `sm_XX`, correctness vs. CPU baseline (assignments, centroids, SSE), `compute-sanitizer` pass (`memcheck`, plus `racecheck`/`synccheck` for shared-memory kernels), and measured `kernel_ms` / `e2e_ms`.
- **Data & Docs:** Store structured benchmark outputs in `results/*.json`, profiler text summaries in `profiles/*.txt`, and cited Markdown write-ups in `docs/*.md`. Keep course/reference PDFs out of git (stored locally in `.references/`).

## Repository Layout
```
├── .agents/              # Agent guidelines, rules, and Slurm automation
├── .github/workflows/    # GitHub Actions CI (CPU build, formatting, JSON checks)
├── docs/                 # Project Markdown design notes and experiment analyses
├── include/              # Shared CUDA utilities and K-Means interfaces
├── src/                  # V0 (cpu) through V5 (streaming) implementations
├── scripts/              # Slurm sbatch jobs, Colab runner, Python verification & plotting
├── tests/                # Correctness & unit tests
├── results/              # Benchmark JSON/CSV outputs and generated figures
└── profiles/             # Nsight Compute / Nsight Systems text summaries
```
