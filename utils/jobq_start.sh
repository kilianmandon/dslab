#!/usr/bin/env bash
# Start one jobq worker per API key as a systemd user unit (jobq-<name>), restarted if killed
# (e.g. by `apikey_ctl.py stop NAME`; a paused key's worker then idles until `resume`).
#   utils/jobq_start.sh [SLOTS] [KEY ...]      default: 14 slots, every key in api_keys.json
#   GEMMA_MAX_CONCURRENT=N utils/jobq_start.sh   per-key cap on parallel Gemma calls (default 4)
#   systemctl --user stop jobq-peer            stop one worker for good (its running jobs go back to pending)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SLOTS=${1:-14}; shift || true
KEYS=("$@"); [ ${#KEYS[@]} -gt 0 ] || mapfile -t KEYS < <(python3 -c 'import json, sys; print("\n".join(json.load(open(sys.argv[1]))))' "$ROOT/api_keys.json")
for k in "${KEYS[@]}"; do
  systemd-run --user --unit="jobq-$k" -E GEMMA_MAX_CONCURRENT="${GEMMA_MAX_CONCURRENT:-4}" -p MemoryMax=${MEMORY_MAX:-6G} -p OOMScoreAdjust=900 -p Restart=always -p RestartSec=30 \
    "$ROOT/llm-exam-solving/.venv/bin/python" -B "$ROOT/utils/jobq.py" worker --key "$k" --slots "$SLOTS"
done
