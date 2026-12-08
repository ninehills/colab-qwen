#!/usr/bin/env bash
# Launch Basalt (main >= 889c97f7b) serving Qwen4-35B-A3B at native 1M (1,048,576) context on Colab G4 (sm_120).
# All paths and runtime options can be overridden via environment variables; extra CLI flags are forwarded via "$@".
set -euo pipefail

DEPLOY_DIR="${DEPLOY_DIR:-/content/qwen4-deploy}"
BASALT_BIN="${BASALT_BIN:-${DEPLOY_DIR}/basalt-src/bin/basalt}"
MODEL_PATH="${MODEL_PATH:-${DEPLOY_DIR}/models/Qwen4-35B-A3B-NVFP4.basalt}"
PYTHON_BIN="${PYTHON_BIN:-}"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen4-35B-A3B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8710}"
API_KEY_FILE="${API_KEY_FILE:-${DEPLOY_DIR}/.api_key}"
ALLOWED_HOST="${ALLOWED_HOST:-.trycloudflare.com}"
PLE_IO="${PLE_IO:-ram}"
KV_DTYPE="${KV_DTYPE:-int8}"
MAX_CONTEXT="${MAX_CONTEXT:-1048576}"
MAX_RUNNING="${MAX_RUNNING:-16}"
DRAFTER="${DRAFTER:-dflash2}"
PROMPT_CACHE="${PROMPT_CACHE:-16}"
CHECKPOINT_POOL_MIB="${CHECKPOINT_POOL_MIB:-16384}"
PROMPT_CACHE_ROOT="${PROMPT_CACHE_ROOT:-512}"
PROMPT_CACHE_EVERY="${PROMPT_CACHE_EVERY:-2048}"
CONVERSATION_CACHE_MIB="${CONVERSATION_CACHE_MIB:-8192}"
CONVERSATION_CACHE_SLOTS="${CONVERSATION_CACHE_SLOTS:-16}"
LOG_FILE="${LOG_FILE:-${DEPLOY_DIR}/logs/prod_server.log}"

if [ -z "$PYTHON_BIN" ]; then
  if [ -x "/opt/envs/basalt/bin/python" ]; then
    PYTHON_BIN="/opt/envs/basalt/bin/python"
  elif [ -x "/opt/envs/vllm-qwen4/bin/python" ]; then
    PYTHON_BIN="/opt/envs/vllm-qwen4/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

if [ ! -x "$BASALT_BIN" ]; then
  echo "ERROR: basalt binary not found or not executable: $BASALT_BIN" >&2
  exit 1
fi
if [ ! -f "$MODEL_PATH" ]; then
  echo "ERROR: basalt model pack not found: $MODEL_PATH" >&2
  exit 1
fi
if [ ! -s "$API_KEY_FILE" ]; then
  echo "ERROR: missing or empty API key file: $API_KEY_FILE (generate with: umask 077 && printf 'qwen4-key-%s\n' \"\$(openssl rand -hex 16)\" > \"$API_KEY_FILE\")" >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG_FILE")"

ARGS=(
  serve "$MODEL_PATH"
  --python "$PYTHON_BIN"
  --alias "$MODEL_ALIAS"
  --host "$HOST"
  --port "$PORT"
  --api-key-file "$API_KEY_FILE"
  --image-remote-only
  --ple-io "$PLE_IO"
  --kv "$KV_DTYPE"
  --max-context "$MAX_CONTEXT"
  --max-running "$MAX_RUNNING"
  --drafter "$DRAFTER"
  --more-samplers on
  --answer-room 0
  --prompt-cache "$PROMPT_CACHE"
  --checkpoint-pool-mib "$CHECKPOINT_POOL_MIB"
  --prompt-cache-root "$PROMPT_CACHE_ROOT"
  --prompt-cache-every "$PROMPT_CACHE_EVERY"
  --conversation-cache-mib "$CONVERSATION_CACHE_MIB"
  --conversation-cache-slots "$CONVERSATION_CACHE_SLOTS"
  --request-lines
)

if [ -n "$ALLOWED_HOST" ]; then
  ARGS+=(--allowed-host "$ALLOWED_HOST")
fi

exec "$BASALT_BIN" "${ARGS[@]}" "$@" >> "$LOG_FILE" 2>&1
