#!/usr/bin/env bash
# ==============================================================================
# sweep_regimes_colab.sh — Synchronized 16-Point V0–V5 Sweep on Google Colab
# ==============================================================================
# Auto-detects the active Colab GPU (Tesla T4 sm_75, A100 sm_80, etc.), builds
# bin/kuda_means_gpu, executes the identical 16-point x V0–V5 matrix as
# scripts/slurm/sweep_regimes.sbatch (SEED=42, ITERS=50, EPS=1e-4, --verify ON),
# and extracts all verified JSONs into local results/<gpu_tag>/.
#
# Usage:
#   ./scripts/colab/sweep_regimes_colab.sh [-s kuda-means] [-t 7200] \
#       [--versions v0,v1,v2,v3,v4,v5] [--git-commit <sha>]
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU_LOCK="${REPO_ROOT}/.agents/scripts/gpu_lock.sh"
if [[ "${KUDA_MEANS_LOCK_HELD_COLAB:-0}" != "1" && -x "$GPU_LOCK" ]]; then
    SELF_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
    exec "$GPU_LOCK" run colab --note "sweep_regimes_colab" -- "$SELF_PATH" "$@"
fi

SESSION="kuda-means"
TIMEOUT="7200"
VERSIONS_CSV="v0,v1,v2,v3,v4,v5"
GIT_COMMIT_ARG="$(git -C "$REPO_ROOT" rev-parse --short HEAD 2>/dev/null || tr -d '[:space:]' < "$REPO_ROOT/.git_commit" 2>/dev/null || true)"

usage() {
    cat <<'EOF'
Usage: sweep_regimes_colab.sh [options]

Options:
  -s, --session <name>     Colab session name (default: kuda-means)
  -t, --timeout <seconds>  Execution timeout in seconds (default: 7200)
      --versions <csv>     Comma-separated versions (default: v0,v1,v2,v3,v4,v5)
      --git-commit <sha>   Git commit SHA for HardwareProvenance
  -h, --help               Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -s|--session)
            SESSION="$2"; shift 2 ;;
        -t|--timeout)
            TIMEOUT="$2"; shift 2 ;;
        --versions)
            VERSIONS_CSV="$2"; shift 2 ;;
        --git-commit)
            GIT_COMMIT_ARG="$2"; shift 2 ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "ERROR: Unknown argument '$1'" >&2
            usage >&2
            exit 1 ;;
    esac
done

if ! command -v colab >/dev/null 2>&1; then
    echo "ERROR: 'colab' CLI not found. Enter 'nix develop' or install google-colab-cli." >&2
    exit 1
fi

if [[ -z "$GIT_COMMIT_ARG" || "$GIT_COMMIT_ARG" == "unknown" ]]; then
    echo "ERROR: Could not resolve git commit SHA. Pass --git-commit <sha>." >&2
    exit 1
fi

TARBALL="$(mktemp /tmp/kuda_means_sweep_src_XXXXXX.tar.gz)"
LAUNCHER="$(mktemp /tmp/kuda_means_sweep_colab_XXXXXX.py)"
COLAB_LOG="$(mktemp /tmp/kuda_means_sweep_out_XXXXXX.log)"
trap 'rm -f "$TARBALL" "$LAUNCHER" "$COLAB_LOG"' EXIT

echo "==> Packaging Makefile, include/, src/, tests/..."
tar -czf "$TARBALL" -C "$REPO_ROOT" \
    --exclude='*.o' --exclude='bin' --exclude='build' \
    Makefile include src tests

python3 - "$TARBALL" "$LAUNCHER" "$VERSIONS_CSV" "$GIT_COMMIT_ARG" << 'PYEOF'
import base64, pathlib, sys, textwrap

tar_path = pathlib.Path(sys.argv[1])
out_path = pathlib.Path(sys.argv[2])
versions_csv = sys.argv[3]
git_commit = sys.argv[4]

b64_data = base64.b64encode(tar_path.read_bytes()).decode("ascii")

script = textwrap.dedent(f"""\
    import base64, io, os, pathlib, re, subprocess, sys, tarfile

    work_dir = pathlib.Path("/content/kuda_means")
    work_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode({b64_data!r})), mode="r:gz") as tf:
        tf.extractall(work_dir)
    os.chdir(work_dir)

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    cap = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip().replace(".", "")
    arch = f"sm_{{cap}}"

    if "4090" in gpu_name:
        gpu_tag = "rtx4090"
    elif "A100" in gpu_name:
        gpu_tag = "a100"
    elif "T4" in gpu_name:
        gpu_tag = "t4"
    else:
        gpu_tag = re.sub(r"[^a-z0-9]", "", gpu_name.lower()) or arch

    print(f"[colab] GPU={{gpu_name}} arch={{arch}} tag={{gpu_tag}}")
    git_commit = {git_commit!r}
    subprocess.run(["make", "clean"], check=True)
    subprocess.run(
        ["make", "gpu", f"ARCH={{arch}}", f"GIT_COMMIT={{git_commit}}", "REQUIRE_GIT_COMMIT=1"],
        check=True,
    )

    results_dir = work_dir / "results" / gpu_tag
    results_dir.mkdir(parents=True, exist_ok=True)

    regimes = [
        (10000, 16, 8), (100000, 16, 8), (1000000, 16, 8), (10000000, 16, 8),
        (100000, 16, 64), (100000, 16, 256), (100000, 128, 8), (100000, 128, 64), (100000, 128, 256),
        (1000000, 16, 64), (1000000, 16, 256), (1000000, 128, 8), (1000000, 128, 64),
        (100000, 32, 512), (100000, 32, 513), (1000000, 32, 16),
    ]
    versions = [v.strip() for v in {versions_csv!r}.split(",") if v.strip()]

    for ver in versions:
        is_cpu = ver in ("v0", "cpu")
        for n, d, k in regimes:
            if is_cpu:
                out_json = results_dir / f"v0_cpu_n{{n}}_d{{d}}_k{{k}}.json"
                warmup, runs = (0, 1) if (n * d * k >= 100000000) else (1, 5)
            else:
                out_json = results_dir / f"{{ver}}_{{arch}}_n{{n}}_d{{d}}_k{{k}}.json"
                warmup, runs = (1, 5)
            cmd = [
                "./bin/kuda_means_gpu", "--version", ver,
                "-n", str(n), "-d", str(d), "-k", str(k),
                "--iters", "50", "--eps", "1e-4", "--seed", "42",
                "--warmup", str(warmup), "--runs", str(runs),
                "--git-commit", {git_commit!r}, "--json", str(out_json),
            ]
            print(f"[sweep] {{ver}} N={{n}} D={{d}} K={{k}} -> {{out_json.name}}", flush=True)
            r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            print(r.stdout, flush=True)
            if r.returncode != 0:
                print(f"[sweep] FAILED with returncode {{r.returncode}}: {{' '.join(cmd)}}", flush=True)
                if out_json.exists():
                    out_json.unlink()
                sys.exit(r.returncode)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        tf.add(results_dir, arcname=gpu_tag)
    print("===KUDA_RESULTS_TAR_B64_BEGIN===")
    print(base64.b64encode(buf.getvalue()).decode("ascii"))
    print("===KUDA_RESULTS_TAR_B64_END===")
""")
out_path.write_text(script)
PYEOF

echo "==> Running 16-point sweep on Colab session '$SESSION'..."
colab exec -s "$SESSION" -f "$LAUNCHER" --timeout "$TIMEOUT" | tee "$COLAB_LOG"

python3 - "$COLAB_LOG" "$REPO_ROOT/results" << 'PYEOF'
import base64, io, pathlib, sys, tarfile

log_text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
dest_root = pathlib.Path(sys.argv[2])
begin = "===KUDA_RESULTS_TAR_B64_BEGIN==="
end = "===KUDA_RESULTS_TAR_B64_END==="
if begin not in log_text or end not in log_text:
    print("ERROR: Result tarball markers not found in Colab output.", file=sys.stderr)
    sys.exit(1)
b64_payload = log_text.split(begin, 1)[1].split(end, 1)[0].strip()
dest_root.mkdir(parents=True, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64_payload)), mode="r:gz") as tf:
    tf.extractall(dest_root)
print(f"==> Extracted Colab sweep results into {dest_root}")
PYEOF
