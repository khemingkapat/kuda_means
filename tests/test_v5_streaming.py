"""Gate C verification tests for V5 multi-stream chunked execution.

Tests cover:
- AC1: Source existence, "v5" registration, pinned host memory (`cudaMallocHost` /
       `cudaFreeHost`), multi-stream async transfers (`cudaStreamCreate*` /
       `cudaMemcpyAsync`), empty-cluster safety, formatting / CPU build.
- AC2: Happy path vs. V0 CPU baseline (N=100000, D=16, K=8) across multiple chunks/streams.
- AC3: Capacity-wall fallback (K=1024, D=32) and unaligned point count (N=99999).
- AC4: compute-sanitizer memcheck / racecheck / synccheck report 0 errors.
- AC5: Any committed results/v5_*.json files conform to schema and HardwareProvenance.

GPU-dependent tests are skipped when bin/kuda_means_gpu (or compute-sanitizer) is absent.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
V5_SRC = REPO_ROOT / "src" / "v5_streaming" / "kmeans_v5.cu"
GPU_BIN = REPO_ROOT / "bin" / "kuda_means_gpu"
RESULTS_DIR = REPO_ROOT / "results"

VERIFY_RE = re.compile(
    r"\[verify\]\s+status=(PASS|FAIL)\s+assignment_mismatches=(\d+)\s+"
    r"max_centroid_abs_diff=([0-9.eE+-]+)\s+sse_rel_diff=([0-9.eE+-]+)"
)
PLAN_RE = re.compile(
    r"\[v5\]\s+streaming plan:\s+chunks=(\d+),\s+chunk_cap=(\d+),\s+"
    r"streams=(\d+),\s+reduction=(shared|global)"
)


def _read_v5_source() -> str:
    if not V5_SRC.exists():
        raise AssertionError(f"Source file does not exist: {V5_SRC}")
    return V5_SRC.read_text(encoding="utf-8")


def _run_v5(n: int, d: int, k: int, max_iters: int) -> subprocess.CompletedProcess[str]:
    args = [
        str(GPU_BIN),
        "--version",
        "v5",
        "-n",
        str(n),
        "-d",
        str(d),
        "-k",
        str(k),
        "--max-iters",
        str(max_iters),
        "--warmup",
        "0",
        "--runs",
        "1",
    ]
    return subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True)


def _parse_verify(stdout: str) -> dict[str, Any]:
    match = VERIFY_RE.search(stdout)
    if not match:
        return {}
    return {
        "status": match.group(1),
        "assignment_mismatches": int(match.group(2)),
        "max_centroid_abs_diff": float(match.group(3)),
        "sse_rel_diff": float(match.group(4)),
    }


def _parse_plan(stderr: str) -> dict[str, Any]:
    match = PLAN_RE.search(stderr)
    if not match:
        return {}
    return {
        "chunks": int(match.group(1)),
        "chunk_cap": int(match.group(2)),
        "streams": int(match.group(3)),
        "reduction": match.group(4),
    }


class TestV5Streaming(unittest.TestCase):
    # =========================================================================
    # Helpers
    # =========================================================================

    def _require_gpu(self) -> None:
        self.assertTrue(V5_SRC.exists(), f"Source file does not exist: {V5_SRC}")
        if not GPU_BIN.exists():
            self.skipTest(f"GPU binary {GPU_BIN} not available on this host")

    def _assert_verified(self, res: subprocess.CompletedProcess[str]) -> dict[str, Any]:
        self.assertEqual(
            res.returncode,
            0,
            f"V5 execution failed (rc={res.returncode}):\n{res.stderr}\n{res.stdout}",
        )
        metrics = _parse_verify(res.stdout)
        self.assertEqual(metrics.get("status"), "PASS", f"Verification failed:\n{res.stdout}")
        self.assertEqual(metrics.get("assignment_mismatches"), 0)
        self.assertLessEqual(metrics.get("max_centroid_abs_diff", 1.0), 1e-3)
        self.assertLessEqual(metrics.get("sse_rel_diff", 1.0), 1e-3)
        return metrics

    # =========================================================================
    # AC1: Structure & Standards
    # =========================================================================

    def test_ac1_source_existence_and_registration(self) -> None:
        """AC1: src/v5_streaming/kmeans_v5.cu exists and registers the 'v5' runner."""
        src = _read_v5_source()
        self.assertRegex(src, r'KUDA_REGISTER_GPU_RUNNER\s*\(\s*"v5"\s*,')

    def test_ac1_pinned_host_memory(self) -> None:
        """AC1: Pinned host memory (cudaMallocHost / cudaFreeHost) used for async transfers."""
        src = _read_v5_source()
        self.assertIn("cudaMallocHost", src, "Must allocate pinned host memory via cudaMallocHost")
        self.assertIn("cudaFreeHost", src, "Must free pinned host memory via cudaFreeHost")

    def test_ac1_multistream_async_transfers(self) -> None:
        """AC1: Multiple CUDA streams and cudaMemcpyAsync used for chunked execution."""
        src = _read_v5_source()
        self.assertRegex(src, r"cudaStreamCreate(WithFlags)?", "Must create CUDA streams")
        self.assertIn("cudaMemcpyAsync", src, "Must use cudaMemcpyAsync for streaming")
        self.assertIn("cudaStreamDestroy", src, "Must destroy CUDA streams cleanly")

    def test_ac1_cuda_error_checks_and_empty_cluster_safety(self) -> None:
        """AC1: CHECK_CUDA, CHECK_LAST_CUDA_ERROR, and empty-cluster guard are present."""
        src = _read_v5_source()
        self.assertIn("CHECK_CUDA(", src)
        self.assertIn("CHECK_LAST_CUDA_ERROR()", src)
        self.assertRegex(src, r"(count\s*==\s*0|counts\[\w+\]\s*==\s*0)")

    def test_ac1_formatting_and_cpu_build(self) -> None:
        """AC1: clang-format clean (when available) and `make cpu` still builds."""
        self.assertTrue(V5_SRC.exists(), f"Source file does not exist: {V5_SRC}")
        clang_format = shutil.which("clang-format")
        if clang_format:
            fmt_res = subprocess.run(
                [clang_format, "--dry-run", "--Werror", str(V5_SRC)],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(fmt_res.returncode, 0, f"clang-format failed:\n{fmt_res.stderr}")

        if not shutil.which("make"):
            self.skipTest("make not available on this host")
        build_res = subprocess.run(["make", "cpu"], cwd=REPO_ROOT, capture_output=True, text=True)
        self.assertEqual(build_res.returncode, 0, f"'make cpu' failed:\n{build_res.stderr}")

    # =========================================================================
    # AC2: Happy path (multi-chunk, multi-stream)
    # =========================================================================

    def test_ac2_happy_path_cpu_verification(self) -> None:
        """AC2: N=100000, D=16, K=8 runs across multiple chunks/streams and matches V0."""
        self._require_gpu()
        res = _run_v5(100000, 16, 8, 50)
        self._assert_verified(res)
        plan = _parse_plan(res.stderr)
        self.assertGreater(plan.get("chunks", 0), 1, res.stderr)
        self.assertGreater(plan.get("streams", 0), 1, res.stderr)
        self.assertEqual(plan.get("reduction"), "shared", res.stderr)

    # =========================================================================
    # AC3: Capacity wall & unaligned point count
    # =========================================================================

    def test_ac3_capacity_wall_fallback(self) -> None:
        """AC3: K=1024, D=32 exceeds shared memory, falls back to global, still verifies."""
        self._require_gpu()
        res = _run_v5(2000, 32, 1024, 5)
        self._assert_verified(res)
        plan = _parse_plan(res.stderr)
        self.assertEqual(plan.get("reduction"), "global", res.stderr)

    def test_ac3_unaligned_points_safety(self) -> None:
        """AC3: N=99999 (partial tail chunk and partial last warp) verifies."""
        self._require_gpu()
        self._assert_verified(_run_v5(99999, 16, 8, 5))

    # =========================================================================
    # AC4: Race freedom (compute-sanitizer)
    # =========================================================================

    def test_ac4_compute_sanitizer_clean(self) -> None:
        """AC4: memcheck, racecheck, synccheck report 0 errors on a small dataset."""
        self._require_gpu()
        sanitizer = shutil.which("compute-sanitizer")
        if not sanitizer:
            self.skipTest("compute-sanitizer not available on this host")

        for tool in ("memcheck", "racecheck", "synccheck"):
            with self.subTest(tool=tool):
                res = subprocess.run(
                    [
                        sanitizer,
                        "--tool",
                        tool,
                        "--error-exitcode",
                        "1",
                        str(GPU_BIN),
                        "--version",
                        "v5",
                        "-n",
                        "4099",
                        "-d",
                        "16",
                        "-k",
                        "8",
                        "--max-iters",
                        "3",
                        "--warmup",
                        "0",
                        "--runs",
                        "1",
                    ],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    res.returncode, 0, f"{tool} reported errors:\n{res.stdout}\n{res.stderr}"
                )
                self.assertRegex(
                    res.stdout + res.stderr,
                    r"(ERROR SUMMARY:\s+0 errors|RACECHECK SUMMARY:\s+0 hazards)",
                )

    # =========================================================================
    # AC5: Benchmark artifact & provenance
    # =========================================================================

    def test_ac5_benchmark_results_schema_and_provenance(self) -> None:
        """AC5: Any committed results/v5_*.json files are verified with full provenance."""
        v5_jsons = sorted(RESULTS_DIR.glob("v5_*.json"))
        if not v5_jsons:
            self.skipTest("No results/v5_*.json benchmark artifact committed yet")

        for path in v5_jsons:
            with self.subTest(path=path.name):
                data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
                for key in ("version", "config", "hardware", "metrics", "verified", "verification"):
                    self.assertIn(key, data, f"Missing top-level key '{key}' in {path.name}")

                self.assertEqual(data["version"], "v5")
                self.assertIs(data["verified"], True)

                verification = data["verification"]
                self.assertIs(verification.get("passed"), True)
                self.assertEqual(verification.get("assignment_mismatches"), 0)
                self.assertLessEqual(float(verification.get("max_centroid_abs_diff", 1.0)), 1e-3)
                self.assertLessEqual(float(verification.get("sse_rel_diff", 1.0)), 1e-3)

                metrics = data["metrics"]
                self.assertGreater(metrics.get("iterations", 0), 0)
                self.assertGreater(metrics.get("sse", 0.0), 0.0)
                self.assertGreater(metrics.get("kernel_ms", 0.0), 0.0)
                self.assertGreaterEqual(metrics.get("e2e_ms", 0.0), metrics.get("kernel_ms", 0.0))
                self.assertGreater(metrics.get("ms_per_iter", 0.0), 0.0)

                hardware = data["hardware"]
                gpu_name = str(hardware.get("gpu_name", "")).strip()
                self.assertTrue(gpu_name)
                self.assertNotEqual(gpu_name, "CPU")
                self.assertRegex(str(hardware.get("compute_cap", "")), r"^sm_\d+$")
                self.assertGreater(hardware.get("sm_count", 0), 0)
                self.assertGreater(hardware.get("global_mem_mb", 0.0), 0.0)
                self.assertNotIn(str(hardware.get("cuda_version", "")).strip(), ("none", ""))
                self.assertNotIn(str(hardware.get("git_commit", "")).strip(), ("unknown", ""))


if __name__ == "__main__":
    unittest.main()
