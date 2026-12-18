#!/bin/bash
# Launch the immutable vLLM 0.19.1 experiment container on one GPU.
#
# This is the only serving entry point the evaluation pipeline needs:
#   * /energy             — per-GPU cumulative mJ from NVML (energy measurement)
#   * /reset_prefix_cache — requires VLLM_SERVER_DEV_MODE=1 (set below)
#   * /v1/...             — OpenAI-compatible chat completions
#
# Run one instance per GPU; give each its own VLLM_PORT and pass the resulting
# URLs to scripts/run_matrix.py --urls.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0 VLLM_PORT=8000 scripts/serving/vllm_serve_energy.sh
#   CUDA_VISIBLE_DEVICES=0 VLLM_PORT=8000 scripts/serving/vllm_serve_energy.sh \
#       --model mistralai/Devstral-Small-2-24B-Instruct-2512
#
# Model to serve, first match wins; it must be a key of reproduction_lock.json
# (backbones: Gemma 4 26B A4B FP8 MoE / Devstral Small 2 24B FP8 dense):
#   1. --model <id>
#   2. VLLM_MODEL in <repo>/.env (read from the file, not from the shell)
#   3. RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic
# A VLLM_MODEL exported in the shell is ignored: a terminal that sourced an old
# .env must not pick the model. The script says so when the two differ.
#
# Env (all optional unless noted, shown with defaults):
#   VLLM_PORT   (required)                  OpenAI API port to serve on
#   REPO_ROOT   <git toplevel>              path to this repository
#   VLLM_IMAGE  librarian-vllm:0.19.1       image built by build_vllm_image.sh
#   VLLM_HF_CACHE <repo>/.cache/huggingface checkpoint cache on large storage
#   VLLM_CACHE    <repo>/.cache/vllm        persistent compile cache
#   VLLM_TMPDIR   <repo>/.cache/tmp         bash / docker / vLLM scratch
#                                           (do not use OS /tmp on shared nodes)

set -euo pipefail

MODEL_ARG=""
while [ $# -gt 0 ]; do
    case "$1" in
        --model) MODEL_ARG="${2:-}"; [ -n "$MODEL_ARG" ] || { echo "ERROR: --model needs a model id"; exit 1; }; shift 2 ;;
        --model=*) MODEL_ARG="${1#--model=}"; shift ;;
        *) echo "ERROR: unknown argument '$1' (the only argument is --model <id>)"; exit 1 ;;
    esac
done

if [ -z "${VLLM_PORT:-}" ]; then
    echo "ERROR: VLLM_PORT not set. Use VLLM_PORT=<port> $0"
    exit 1
fi

REPO_ROOT="${REPO_ROOT:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel 2>/dev/null || pwd)}"
SHELL_MODEL="${VLLM_MODEL:-}"
ENV_MODEL=""
if [ -f "$REPO_ROOT/.env" ]; then
    ENV_MODEL="$(sed -n 's/^[[:space:]]*\(export[[:space:]]\+\)\?VLLM_MODEL=//p' "$REPO_ROOT/.env" \
        | tail -n 1 | sed 's/[[:space:]]*#.*$//; s/^["'\'']//; s/["'\'']$//')"
fi
if [ -n "$MODEL_ARG" ]; then
    VLLM_MODEL="$MODEL_ARG"; MODEL_SOURCE="--model"
elif [ -n "$ENV_MODEL" ]; then
    VLLM_MODEL="$ENV_MODEL"; MODEL_SOURCE="$REPO_ROOT/.env"
else
    VLLM_MODEL="RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic"; MODEL_SOURCE="default"
fi
if [ -n "$SHELL_MODEL" ] && [ "$SHELL_MODEL" != "$VLLM_MODEL" ]; then
    echo "NOTE: ignoring VLLM_MODEL=$SHELL_MODEL from the shell; serving $VLLM_MODEL" \
         "(from $MODEL_SOURCE). Pass --model to serve another locked model."
fi
VLLM_IMAGE="${VLLM_IMAGE:-librarian-vllm:0.19.1}"
VLLM_HF_CACHE="${VLLM_HF_CACHE:-$REPO_ROOT/.cache/huggingface}"
VLLM_CACHE="${VLLM_CACHE:-$REPO_ROOT/.cache/vllm}"
# Shared-node OS disks are often full; here-docs and container /tmp must
# live on the same volume as the repo (typically /raid), not /.
VLLM_TMPDIR="${VLLM_TMPDIR:-$REPO_ROOT/.cache/tmp}"
export TMPDIR="$VLLM_TMPDIR"
LOCK_FILE="$REPO_ROOT/scripts/serving/reproduction_lock.json"
mkdir -p "$VLLM_HF_CACHE" "$VLLM_CACHE" "$VLLM_TMPDIR"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] || [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
    echo "ERROR: set CUDA_VISIBLE_DEVICES to exactly one GPU (for example, 0)."
    exit 1
fi

if ! LOCK_OUTPUT="$(python3 - "$LOCK_FILE" "$VLLM_MODEL" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    lock = json.load(f)
if lock.get("schema_version") != 2:
    raise SystemExit(f"{sys.argv[1]} must have schema_version 2")
entry = lock["models"].get(sys.argv[2])
if entry is None:
    raise SystemExit(
        f"model {sys.argv[2]!r} is absent from {sys.argv[1]}; locked models: "
        + ", ".join(sorted(lock["models"]))
    )
print(entry["revision"])
print(lock["vllm_version"])
print(lock["minimum_vllm_version"])
print(entry["tool_call_parser"])
print(lock["reproduction_status"])
print(entry.get("reasoning_parser") or "")
print(entry.get("chat_template") or "")
PY
)"; then
    exit 1
fi
readarray -t LOCK_VALUES <<<"$LOCK_OUTPUT"
MODEL_REVISION="${LOCK_VALUES[0]}"
LOCKED_VLLM_VERSION="${LOCK_VALUES[1]}"
MINIMUM_VLLM_VERSION="${LOCK_VALUES[2]}"
TOOL_CALL_PARSER="${LOCK_VALUES[3]}"
REPRODUCTION_STATUS="${LOCK_VALUES[4]}"
REASONING_PARSER="${LOCK_VALUES[5]:-}"
CHAT_TEMPLATE="${LOCK_VALUES[6]:-}"

# Per model serving flags come only from the lock, so every worker serving the
# same model gets identical flags.
MODEL_ARGS=()
if [ -n "$REASONING_PARSER" ]; then
    MODEL_ARGS+=(--reasoning-parser "$REASONING_PARSER")
fi
if [ -n "$CHAT_TEMPLATE" ]; then
    MODEL_ARGS+=(--chat-template "$CHAT_TEMPLATE")
fi

if ! IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$VLLM_IMAGE" 2>/dev/null)"; then
    echo "ERROR: serving image $VLLM_IMAGE is not built locally."
    echo "Run: scripts/serving/build_vllm_image.sh"
    exit 1
fi

mkdir -p "$REPO_ROOT/logs/serving"
SERVER_LOG="$REPO_ROOT/logs/serving/vllm_${VLLM_PORT}_$(date -u +%Y%m%dT%H%M%SZ).log"
REPO_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
if [ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null)" ]; then
    REPO_DIRTY=1
else
    REPO_DIRTY=0
fi

echo "=== vLLM Server (1 GPU) ==="
echo "Node: $(hostname)"
echo "GPU:  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo n/a)"
echo "Port: $VLLM_PORT   Model: $VLLM_MODEL"
echo "Revision: $MODEL_REVISION"
echo "Tool parser: $TOOL_CALL_PARSER   Reasoning parser: ${REASONING_PARSER:-none}"
echo "Image: $IMAGE_ID"
echo "Server log: $SERVER_LOG"
echo "==========================="

DOCKER_ENV=(
    --env CUDA_VISIBLE_DEVICES=0
    --env VLLM_SERVER_DEV_MODE=1
    --env VLLM_EXPECTED_VERSION="$LOCKED_VLLM_VERSION"
    --env VLLM_MIN_VERSION="$MINIMUM_VLLM_VERSION"
    --env VLLM_EXPECTED_TOOL_PARSER="$TOOL_CALL_PARSER"
    --env VLLM_EXPECTED_MODEL="$VLLM_MODEL"
    --env VLLM_MODEL_REVISION="$MODEL_REVISION"
    --env VLLM_IMAGE_DIGEST="$IMAGE_ID"
    --env LIBRARIAN_GIT_COMMIT="$REPO_COMMIT"
    --env LIBRARIAN_GIT_DIRTY="$REPO_DIRTY"
    --env LIBRARIAN_REPRODUCTION_STATUS="$REPRODUCTION_STATUS"
)
if [ -n "${HF_TOKEN:-}" ]; then
    DOCKER_ENV+=(--env HF_TOKEN)
fi
if [ -n "${VLLM_ENABLE_CUDA_COMPATIBILITY:-}" ]; then
    DOCKER_ENV+=(--env VLLM_ENABLE_CUDA_COMPATIBILITY)
fi

# Resolve the tag to an immutable image ID before launch. Each server is
# single-GPU and foregrounded; tee preserves a persistent diagnostic log.
set +e
docker run --rm \
    --name "librarian-vllm-$VLLM_PORT" \
    --gpus "device=$CUDA_VISIBLE_DEVICES" \
    --ipc host \
    --publish "$VLLM_PORT:8000" \
    --volume "$VLLM_HF_CACHE:/root/.cache/huggingface" \
    --volume "$VLLM_CACHE:/root/.cache/vllm" \
    --volume "$VLLM_TMPDIR:/tmp" \
    "${DOCKER_ENV[@]}" \
    "$IMAGE_ID" \
    serve "$VLLM_MODEL" \
    --revision "$MODEL_REVISION" \
    --tokenizer-revision "$MODEL_REVISION" \
    --port 8000 \
    --max-model-len 131072 \
    --gpu-memory-utilization 0.95 \
    --trust-remote-code \
    --dtype auto \
    --enable-prefix-caching \
    --enable-prompt-tokens-details \
    --enable-auto-tool-choice \
    --tool-call-parser "$TOOL_CALL_PARSER" \
    "${MODEL_ARGS[@]}" 2>&1 | tee -a "$SERVER_LOG"
status=${PIPESTATUS[0]}
set -e
exit "$status"
