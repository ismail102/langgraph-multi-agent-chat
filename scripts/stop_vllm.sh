#!/usr/bin/env bash
# Stops a vLLM server started with VLLM_BACKGROUND=1 scripts/start_vllm.sh.
#
# Kills the whole process TREE, not just the recorded top-level PID:
# `vllm serve` spawns separate EngineCore/GPU-worker child processes that
# hold the actual CUDA memory, and killing only the parent (especially via
# SIGKILL, which gives it no chance to forward the signal) can leave them
# running as orphans still pinning GPU memory after this script reports
# success -- this happened in practice once already.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
LOG_FILE="${VLLM_LOG_FILE:-$PROJECT_DIR/logs/vllm.log}"
PID_FILE="$(dirname "$LOG_FILE")/vllm.pid"

if [ ! -f "$PID_FILE" ]; then
    echo "No pid file at $PID_FILE -- nothing to stop (or it wasn't started with VLLM_BACKGROUND=1)." >&2
    exit 1
fi

PID="$(cat "$PID_FILE")"
if ! kill -0 "$PID" 2>/dev/null; then
    echo "Process $PID is not running; removing stale pid file."
    rm -f "$PID_FILE"
    exit 0
fi

# Recursively collect PID and all descendants (EngineCore, GPU workers, ...).
collect_tree() {
    local pid="$1"
    echo "$pid"
    for child in $(pgrep -P "$pid" 2>/dev/null); do
        collect_tree "$child"
    done
}

PIDS=($(collect_tree "$PID"))
echo "Stopping vLLM (pid $PID, ${#PIDS[@]} process(es) in its tree)..."
kill "${PIDS[@]}" 2>/dev/null || true

for _ in $(seq 1 30); do
    still_alive=0
    for p in "${PIDS[@]}"; do
        kill -0 "$p" 2>/dev/null && still_alive=1
    done
    [ "$still_alive" = 0 ] && { echo "Stopped."; rm -f "$PID_FILE"; exit 0; }
    sleep 1
done

echo "Still running after 30s, sending SIGKILL to the whole tree." >&2
# Re-collect in case any child spawned grandchildren since the first pass.
PIDS=($(collect_tree "$PID"))
kill -9 "${PIDS[@]}" 2>/dev/null || true
rm -f "$PID_FILE"
