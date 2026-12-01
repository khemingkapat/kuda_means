"""Tests for git_commit provenance fallback and fail-fast guards."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _clean_make_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("GIT_COMMIT", None)
    env.pop("REQUIRE_GIT_COMMIT", None)
    return env


class TestGitCommitProvenance(unittest.TestCase):
    """Verify remote builds without .git resolve KUDA_GIT_COMMIT and fail fast if missing."""

    def test_makefile_uses_git_commit_file_when_no_git_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            shutil.copy2(REPO_ROOT / "Makefile", tmp_path / "Makefile")
            (tmp_path / ".git_commit").write_text("  abc1234 \n", encoding="utf-8")

            proc_flags = subprocess.run(
                ["make", "-pn", "REQUIRE_GIT_COMMIT=1", "info"],
                cwd=tmp_path,
                env=_clean_make_env(),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('KUDA_GIT_COMMIT=\\"abc1234\\"', proc_flags.stdout)

    def test_makefile_falls_back_to_unknown_when_no_git_or_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            shutil.copy2(REPO_ROOT / "Makefile", tmp_path / "Makefile")

            proc = subprocess.run(
                ["make", "-pn", "info"],
                cwd=tmp_path,
                env=_clean_make_env(),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('KUDA_GIT_COMMIT=\\"unknown\\"', proc.stdout)

    def test_makefile_whitespace_only_git_commit_file_falls_back_to_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            shutil.copy2(REPO_ROOT / "Makefile", tmp_path / "Makefile")
            (tmp_path / ".git_commit").write_text("   \n\t\n", encoding="utf-8")

            proc = subprocess.run(
                ["make", "-pn", "info"],
                cwd=tmp_path,
                env=_clean_make_env(),
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('KUDA_GIT_COMMIT=\\"unknown\\"', proc.stdout)

    def test_makefile_require_git_commit_fails_when_unknown(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            shutil.copy2(REPO_ROOT / "Makefile", tmp_path / "Makefile")

            proc = subprocess.run(
                ["make", "REQUIRE_GIT_COMMIT=1", "info"],
                cwd=tmp_path,
                env=_clean_make_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("GIT_COMMIT resolved to 'unknown'", proc.stderr)

    def test_makefile_require_git_commit_fails_when_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            shutil.copy2(REPO_ROOT / "Makefile", tmp_path / "Makefile")

            proc = subprocess.run(
                ["make", "GIT_COMMIT=", "REQUIRE_GIT_COMMIT=1", "info"],
                cwd=tmp_path,
                env=_clean_make_env(),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("GIT_COMMIT is empty", proc.stderr)

    def test_slurm_ctl_stages_and_cleans_git_commit_file(self) -> None:
        slurm_ctl = (REPO_ROOT / ".agents" / "scripts" / "slurm_ctl.sh").read_text(encoding="utf-8")
        include_idx = slurm_ctl.find("--include='.git_commit'")
        exclude_idx = slurm_ctl.find("--exclude='*'")
        self.assertGreater(include_idx, 0)
        self.assertGreater(exclude_idx, include_idx)
        self.assertIn('rm -f "$REPO_ROOT/.git_commit"', slurm_ctl)

    def test_slurm_sbatch_scripts_require_git_commit(self) -> None:
        sbatch_dir = REPO_ROOT / "scripts" / "slurm"
        sbatch_files = sorted(sbatch_dir.glob("*.sbatch"))
        self.assertTrue(sbatch_files)
        for path in sbatch_files:
            with self.subTest(path=path.name):
                self.assertIn("REQUIRE_GIT_COMMIT=1", path.read_text(encoding="utf-8"))

    def test_colab_scripts_forward_safely_and_require_git_commit(self) -> None:
        for rel in ("scripts/colab/colab_build_and_run.sh", "scripts/colab/sweep_regimes_colab.sh"):
            with self.subTest(script=rel):
                content = (REPO_ROOT / rel).read_text(encoding="utf-8")
                self.assertIn("git_commit = {git_commit!r}", content)
                self.assertIn("REQUIRE_GIT_COMMIT=1", content)
                self.assertIn('== "unknown"', content)

    def test_gitignore_ignores_git_commit_file(self) -> None:
        gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".git_commit", gitignore.splitlines())


if __name__ == "__main__":
    unittest.main()
