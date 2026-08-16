#!/usr/bin/env bash
# Starts a DEDICATED vLLM OpenAI-compatible server -- only needed if you're
# not reusing the sibling vllm-multi-agent-chat project's already-running
# server (the default, see .env.example's VLLM_BASE_URL). This machine
# allocates specific GPUs per user, so VLLM_GPU_DEVICES is REQUIRED below
# (no default) -- guessing a GPU number here previously OOM'd an orphaned
# process onto a GPU that wasn't allocated. Check `nvidia-smi` for what's
# actually free/yours before running this.
#
# Model + parser are coupled: --tool-call-parser is model-family-specific.
# Verified for this project (vLLM tool_calling docs, checked 2026-08-16):
#   Qwen2.5-Instruct family (incl. Qwen2.5-VL) -> hermes
#   Mistral / Mixtral Instruct                 -> mistral
#   Llama-3.1/3.2 Instruct                     -> llama3_json
#   Qwen3                                      -> qwen3_xml
#   IBM Granite                                -> granite
# Usage-stats telemetry (vLLM phones home on startup unless told not to)
# has been observed to hang for 10+ minutes on this machine's network --
# disabled by default so `vllm serve` doesn't stall silently after loading
# the model. Set VLLM_ENABLE_TELEMETRY=1 to opt back in.
if [ "${VLLM_ENABLE_TELEMETRY:-0}" != "1" ]; then
    export VLLM_NO_USAGE_STATS=1
    export VLLM_DO_NOT_TRACK=1
    export HF_HUB_DISABLE_TELEMETRY=1
fi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# This project's own .venv deliberately does NOT bundle vllm/torch/transformers
# (it uses --system-site-packages against the base conda env for the ML
# stack, to avoid re-downloading gigabytes of the same wheels the sibling
# project already installed). The base conda env's own `vllm` happens to be
# broken here (an installed-transformers/vllm version mismatch registers
# "aimv2" twice and crashes on import -- unrelated to this project). Rather
# than fight that, reuse the sibling vllm-multi-agent-chat project's known-
# working isolated venv to run the `vllm serve` subprocess; override
# VLLM_BIN to point at a different install (e.g. your own dedicated vllm
# venv) if you'd rather not depend on the sibling project.
SIBLING_VLLM_BIN="$(dirname "$PROJECT_DIR")/vllm-multi-agent-chat/.venv/bin/vllm"
if [ -n "${VLLM_BIN:-}" ]; then
    VLLM_CMD="$VLLM_BIN"
elif [ -x "$SIBLING_VLLM_BIN" ]; then
    VLLM_CMD="$SIBLING_VLLM_BIN"
else
    VLLM_CMD="vllm"
fi

MODEL="${LLM_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
PORT="${VLLM_PORT:-8002}"
TOOL_CALL_PARSER="${VLLM_TOOL_CALL_PARSER:-hermes}"

# No default: this machine allocates specific GPUs per user, and guessing
# wrong OOMs a GPU that isn't yours. Set to the physical GPU index/indices
# you actually have allocated (check `nvidia-smi` first).
if [ -z "${VLLM_GPU_DEVICES:-}" ]; then
    echo "VLLM_GPU_DEVICES is not set -- refusing to guess a GPU." >&2
    echo "Check 'nvidia-smi' for a GPU you actually have allocated, then:" >&2
    echo "  VLLM_GPU_DEVICES=<n> scripts/start_vllm.sh" >&2
    exit 1
fi
export CUDA_VISIBLE_DEVICES="$VLLM_GPU_DEVICES"
TP_SIZE="${VLLM_TENSOR_PARALLEL_SIZE:-1}"

LOG_FILE="${VLLM_LOG_FILE:-$PROJECT_DIR/logs/vllm.log}"
PID_FILE="$(dirname "$LOG_FILE")/vllm.pid"
mkdir -p "$(dirname "$LOG_FILE")"

CMD=("$VLLM_CMD" serve "$MODEL"
    --port "$PORT"
    --enable-auto-tool-choice
    --tool-call-parser "$TOOL_CALL_PARSER"
    --tensor-parallel-size "$TP_SIZE")

echo "vLLM config: bin=$VLLM_CMD model=$MODEL port=$PORT tool_call_parser=$TOOL_CALL_PARSER " \
    "gpus=$CUDA_VISIBLE_DEVICES tensor_parallel_size=$TP_SIZE log_file=$LOG_FILE"

if [ "${VLLM_BACKGROUND:-0}" = "1" ]; then
    if [ -f "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
        echo "Already running (pid $(cat "$PID_FILE")). Run scripts/stop_vllm.sh first to restart." >&2
        exit 1
    fi
    nohup "${CMD[@]}" > "$LOG_FILE" 2>&1 &
    echo $! > "$PID_FILE"
    echo "Started in background: pid $(cat "$PID_FILE"), logging to $LOG_FILE"
    echo "Tail it with: tail -f $LOG_FILE"
    echo "Stop it with:  scripts/stop_vllm.sh"
else
    echo "Running in foreground (Ctrl-C to stop); output also tee'd to $LOG_FILE"
    "${CMD[@]}" 2>&1 | tee "$LOG_FILE"
fi
