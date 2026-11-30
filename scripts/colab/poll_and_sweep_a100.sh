#!/usr/bin/env bash
# ==============================================================================
# poll_and_sweep_a100.sh — Background Colab A100 Poller & Automated Sweeper
# ==============================================================================
# Usage:
#   ./scripts/colab/poll_and_sweep_a100.sh [interval_secs]
# ==============================================================================

set -euo pipefail

INTERVAL="${1:-900}" # default: retry every 15 minutes (900s)
DEADLINE_HOUR="${2:-20}" # default: 20:00 (8:00 PM local time)
SESSION="kuda-a100"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

echo "=================================================================="
echo ">> [Colab A100 Poller] Starting daemon..."
echo "   Interval: ${INTERVAL}s (15 min)"
echo "   Deadline: ${DEADLINE_HOUR}:00 local time"
echo "=================================================================="

attempt=1
while true; do
    current_hour="$(date +"%H" | sed 's/^0*//')"
    current_hour="${current_hour:-0}"
    if (( current_hour >= DEADLINE_HOUR )); then
        echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Deadline reached (${DEADLINE_HOUR}:00). Stopping A100 poller."
        colab stop -s "${SESSION}" >/dev/null 2>&1 || true
        exit 0
    fi
    echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] Attempt #${attempt}: Requesting Colab A100 runtime..."
    colab stop -s "${SESSION}" >/dev/null 2>&1 || true

    if colab new -s "${SESSION}" --gpu A100 >/dev/null 2>&1; then
        echo "=================================================================="
        echo ">> [SUCCESS] Colab A100 session '${SESSION}' allocated!"
        echo "=================================================================="
        
        # Verify GPU
        echo ">> Verifying GPU..."
        check_file="$(mktemp /tmp/kuda_a100_chk_XXXXXX.py)"
        cat << 'PYEOF' > "${check_file}"
import subprocess
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,compute_cap,memory.total', '--format=csv,noheader'], text=True).strip())
PYEOF
        colab exec -s "${SESSION}" -f "${check_file}"
        rm -f "${check_file}"

        echo ">> Launching 16-point sweep on A100..."
        if ./scripts/colab/sweep_regimes_colab.sh -s "${SESSION}"; then
            echo "=================================================================="
            echo ">> [COMPLETE] A100 sweep finished and artifacts extracted to results/a100/!"
            echo "=================================================================="
            colab stop -s "${SESSION}" || true
            exit 0
        else
            echo "ERROR: Sweep execution failed on A100!" >&2
            colab stop -s "${SESSION}" || true
            exit 1
        fi
    else
        echo "[$(date -u +"%Y-%m-%dT%H:%M:%SZ")] A100 currently unavailable (503 / pool exhausted). Sleeping ${INTERVAL}s..."
    fi

    attempt=$((attempt + 1))
    sleep "$INTERVAL"
done
