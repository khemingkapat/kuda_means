#!/usr/bin/env bash
# ==============================================================================
# auto_sweep_colab.sh — Fully Automated Colab Multi-GPU Runner (T4 -> A100)
# ==============================================================================
# Automates:
#   1. Spawns T4 Colab runtime (`colab new -s kuda-t4 --gpu T4`)
#   2. Runs 16-point sweep via `scripts/colab/sweep_regimes_colab.sh -s kuda-t4`
#   3. Terminates T4 session (`colab stop -s kuda-t4`)
#   4. Spawns A100 Colab runtime (`colab new -s kuda-a100 --gpu A100`)
#   5. Runs 16-point sweep via `scripts/colab/sweep_regimes_colab.sh -s kuda-a100`
#   6. Terminates A100 session (`colab stop -s kuda-a100`)
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

colab_run_gpu() {
    local gpu_type="$1"
    local session_name="kuda-${gpu_type,,}"

    echo "=================================================================="
    echo ">> [Colab] Starting automated sweep on GPU: ${gpu_type} (Session: ${session_name})"
    echo "=================================================================="

    # Ensure clean slate
    colab stop -s "${session_name}" >/dev/null 2>&1 || true

    echo ">> [1/4] Spawning Colab session with --gpu ${gpu_type}..."
    colab new -s "${session_name}" --gpu "${gpu_type}"

    echo ">> [2/4] Verifying GPU allocation in session..."
    local check_file
    check_file="$(mktemp /tmp/kuda_colab_check_XXXXXX.py)"
    cat << 'PYEOF' > "${check_file}"
import subprocess
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'], text=True).strip())
PYEOF
    colab exec -s "${session_name}" -f "${check_file}"
    rm -f "${check_file}"

    echo ">> [3/4] Launching 16-point sweep..."
    if ! ./scripts/colab/sweep_regimes_colab.sh -s "${session_name}"; then
        echo "ERROR: Sweep failed on Colab ${gpu_type}!" >&2
        colab stop -s "${session_name}" || true
        return 1
    fi

    echo ">> [4/4] Terminating Colab session ${session_name} to release compute units..."
    colab stop -s "${session_name}"
    echo ">> [Colab] Completed ${gpu_type} successfully!"
}

# 1. Run T4
colab_run_gpu "T4"

# Brief cooldown
sleep 5

# 2. Run A100
colab_run_gpu "A100"

echo "=================================================================="
echo ">> All automated Colab sweeps completed successfully!"
echo "=================================================================="
