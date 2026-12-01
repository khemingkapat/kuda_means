# Report Traceability (`docs/report/main.tex`)

Every performance number in the report comes from a committed `results/*.json` or `profiles/*.txt` file. Analysis documents in `docs/` are cited only where they summarize those files.

## Build
```bash
cd docs/report
pdflatex main && bibtex main && pdflatex main && pdflatex main
```
Figures are read from `results/figures/` (`\graphicspath{{../../results/figures/}}`, including `rtx4090/`, `a100/`, and `t4/`). `references.bib` is a copy of `docs/references.bib`.

## Tables and Figures
| Item | Content | Source |
| :--- | :--- | :--- |
| Table I (`tab:dof`) | Degrees of Freedom (Axes 1–3) | Conceptual synthesis of Sections II-A/B & `docs/weakness_taxonomy.md` |
| Table II (`tab:ncu`) | V1→V3 bottleneck progression, Tesla T4, $N=10^6, D=32, K=16$ | `results/v1_t4_n1m_d32_k16.json` (commit `754c451`), `results/v2_t4_n1m_d32_k16.json`, `results/v3_t4_n1m_d32_k16.json` (commit `f9578a1`); `profiles/v1_ncu.txt`, `profiles/v2_ncu.txt`, `profiles/v3_ncu.txt` |
| Table III (`tab:sweep`) | 16-regime kernel times V0–V5, RTX 4090 | `results/rtx4090/v{0..5}_*.json` (96 files, `verified: true`, `git_commit: unknown`), `kernel_ms` rounded to 0.01 ms (GPU) / 0.1 ms (V0); speedup = V0 / fastest GPU |
| Table IV (`tab:dispatch`) | Failure regimes & `Auto-Lloyd` dispatch rules | Summary of Sections III–IV; each entry traces to the files listed below |
| Fig. 1 (`fig:e2e`) | `rtx4090/kernel_vs_e2e.pdf` | `scripts/plot_results.py` over `results/rtx4090/*.json` |
| Fig. 2 (`fig:speedup`) | `rtx4090/speedup_vs_v0.pdf` | `scripts/plot_results.py` over `results/rtx4090/*.json` |
| Fig. 3 (`fig:crossover`) | 3-GPU `regime_crossover.pdf` triptych (`rtx4090/`, `a100/`, `t4/`) | `scripts/plot_results.py` over `results/{rtx4090,a100,t4}/*.json` |

## Numbers in the Text
| Claim | Value(s) | Source |
| :--- | :--- | :--- |
| V4 GEMM vs. V3 fused kernel, T4, $(10^5,128,256)$ | 62.82 ms, DRAM 94.55 %; 4.69 + 1.24 ms, IPC 2.18 | `profiles/v3_ncu_d128_k256.txt`, `profiles/v4_ncu_d128_k256.txt` |
| V4 accumulation vs. GEMM, T4, $(10^6,32,16)$ | 11.95 ms vs. 4.02 ms | `profiles/v4_ncu.txt` |
| V3 shared-memory bank conflicts | 6.4-way | `profiles/v3_ncu.txt` |
| V5 vs. V3, RTX 4090, $(10^4,16,8)$ `e2e_ms` | 0.92 vs. 1.96 ms (`0.922669` vs. `1.955552`) | `results/rtx4090/v{3,5}_sm_89_n10000_d16_k8.json` |
| V5 vs. V3, RTX 4090, $(10^6,32,16)$ | 84.90 / 260.30 ms vs. 51.66 / 58.57 ms | `results/v5_n1m_d32_k16.json`, `results/v3_rtx4090_n1m_d32_k16.json` (commit `3b8202a`) |
| V5 PCIe traffic | 2,816.008 MB in 111.21 ms (≈25.3 GB/s, derived) | `profiles/v5_nsys.txt` |
| V2 constant-memory step per iteration, $(10^5,32,512\to513)$ | RTX 4090 0.745 → 0.934 ms; A100 1.147 → 1.438 ms; T4 13.329 → 7.796 ms (`ms_per_iter`) | `results/{rtx4090,a100,t4}/v2_sm_*_n100000_d32_k51{2,3}.json` |
| V2 constant-memory step, T4, fixed 10 iterations | 1700.79 → 758.00 ms | `profiles/v2_constant_wall_t4.txt` |
| Other GPUs: V3 at $(10^7,16,8)$ | A100 136.13, RTX 4090 167.22, T4 1188.65 ms | `results/{a100,rtx4090,t4}/v3_sm_*_n10000000_d16_k8.json` |
| Other GPUs: V4 at $(10^5,128,256)$ | 13.15 / 28.03 / 85.24 ms (RTX 4090 / A100 / T4) | `results/{rtx4090,a100,t4}/v4_sm_*_n100000_d128_k256.json` |
| T4: V2 fastest at moderate $K$ | V2 21.80 / 44.56 ms vs. V4 35.63 / 48.54 ms at $(10^5,16,64)$ / $(10^5,16,256)$ | `results/t4/v{2,4}_sm_75_n100000_d16_k{64,256}.json` |
| V2 constant vs. `__ldg`, T4 `ncu` | DRAM 61.10 %, L2 hit 50.72 % vs. 96.19 % | `profiles/v2_ncu_d32_k512.txt`, `profiles/v2_ncu_d32_k513.txt` |
| V3 shared-memory limit, T4 | $K=252$: 417.88 ms; $K=253$: 767.59 ms | `profiles/v3_capacity_sweep_t4.txt` |
| FMA cross-check, T4 | 56 mismatches (V1–V3); 0 with `-fmad=false` | `profiles/v3_capacity_sweep_t4.txt` |
| FMA signature, RTX 4090 | 157 / 2384 / 1291 / 304 mismatches, identical across V1–V5 | `results/rtx4090/v{1..5}_sm_89_n{1000000,10000000}_*.json` |
| V4 cancellation | 54–578 mismatches raw; 0 with re-rank; 0.04–6.35 % re-scored | `profiles/v4_cancellation_t4.txt`, `profiles/v4_regime_sweep_t4.txt` |
| V4 re-rank cost | +8–19 % (close calls), +31–155 % (all) | `profiles/v4_regime_sweep_t4.txt` (computed in `docs/v4_analysis.md`) |
| Colab session variance | V3 5.41 vs. 7.05 ms per iteration, same code and shape | `results/v3_t4_n1m_d32_k16.json` (`ms_per_iter` 5.410664), `profiles/v3_capacity_sweep_t4.txt` ($K=16$ line, `ms_per_iter=7.0483`) |
| e-means speedup and epochs | 9.5–45.5×, 1.4–2.6 epochs | Literature claim, `bessa2026emeans` (via `docs/weakness_taxonomy.md`) |

## Derived Values (not stored verbatim in any file)
| Value | Formula (Table II `kernel_ms`) |
| :--- | :--- |
| 0.67–0.94 | V3 / V4 over the six $K=8$ rows (min $167.22/250.83$, max $23.29/24.69$) |
| 1.07, 1.01 | V3 / V4 at $(10^5,16,64)$ = $5.89/5.51$; $(10^6,16,64)$ = $37.94/37.73$ |
| 2.46 | V3 / V4 at $(10^5,16,256)$ = $13.17/5.36$ |
| 4.61 | V3 / V4 at $(10^5,128,256)$ = $60.69/13.15$ |
| 13.8× | V1 / V3 at $(10^7,16,8)$ = $2301.14/167.22$ |
| 25.4 %, 25.5 %, 1.71× | V2 `ms_per_iter` ratios $K=513/512$: $0.934203/0.744833$ (RTX 4090), $1.438486/1.146516$ (A100); T4 $13.328788/7.795529$ |
| 3.07× | V1 / V2 on T4 = $983.94/320.20$ |
| ~390× | $N(D+1)$ global atomics (V2) / $160 \times K(D+1)$ block flushes (V3), from `docs/v3_analysis.md` |
| 2.13× | RTX 4090 vs. A100 V4 at $(10^5,128,256)$ = $28.03/13.15$ |
| 1.50× | V4 / V3 at $(10^7,16,8)$ = $250.83/167.22$ |
| 13.7× | V2 / V3 at $(10^7,16,8)$ = $2294.47/167.22$ |

## Known Traceability Gap
The 96 RTX 4090 sweep files record `"git_commit": "unknown"` because the sweep ran outside a git checkout. They trace to PR #45 (merged as `b9a8a20`), not to a commit hash. The A100 and T4 sweeps record `8183203` and `cd6b025`. Re-running the RTX 4090 sweep with `--git-commit <sha>` would close this gap.
