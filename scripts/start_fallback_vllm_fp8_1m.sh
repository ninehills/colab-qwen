#!/usr/bin/env bash
# Launch vLLM (0.35.0rc1+) serving official Qwen/Qwen4-35B-A3B-FP8 at native 1M (1,048,576) context on Colab G4 (sm_120).
# High-precision official FP8 fallback with native MTP k=3, CPU Engram offload, and FP8 KV + indexer KV cache.
set -euo pipefail

DEPLOY_DIR="${DEPLOY_DIR:-/content/qwen4-deploy}"
VLLM_VENV="${VLLM_VENV:-/opt/envs/vllm-qwen4}"
MODEL_PATH="${MODEL_PATH:-${DEPLOY_DIR}/models/Qwen4-35B-A3B-FP8}"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen4-35B-A3B}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8710}"
API_KEY_FILE="${API_KEY_FILE:-${DEPLOY_DIR}/.api_key}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.92}"
KV_DTYPE="${KV_DTYPE:-fp8}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
MTP_NUM_TOKENS="${MTP_NUM_TOKENS:-3}"
LOG_FILE="${LOG_FILE:-${DEPLOY_DIR}/logs/fallback_vllm_fp8_1m.log}"

export PATH="${VLLM_VENV}/bin:${PATH}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export VLLM_USE_RUST_FRONTEND="${VLLM_USE_RUST_FRONTEND:-1}"

if [ ! -x "${VLLM_VENV}/bin/vllm" ]; then
  echo "ERROR: vllm binary not found in VLLM_VENV: ${VLLM_VENV}/bin/vllm" >&2
  exit 1
fi
if [ ! -d "$MODEL_PATH" ]; then
  echo "ERROR: FP8 model directory not found: $MODEL_PATH" >&2
  exit 1
fi
if [ ! -s "$API_KEY_FILE" ]; then
  echo "ERROR: missing or empty API key file: $API_KEY_FILE" >&2
  exit 1
fi

API_KEY="$(head -n 1 "$API_KEY_FILE" | tr -d '\r\n')"
if [ -z "$API_KEY" ]; then
  echo "ERROR: empty API key in $API_KEY_FILE" >&2
  exit 1
fi

mkdir -p "$(dirname "$LOG_FILE")"

exec "${VLLM_VENV}/bin/vllm" serve "$MODEL_PATH" \
  --served-model-name "$MODEL_ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  --api-key "$API_KEY" \
  --trust-remote-code \
  --language-model-only \
  --skip-mm-profiling \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEM_UTIL" \
  --disable-flashinfer-autotune \
  --kv-cache-dtype "$KV_DTYPE" \
  --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE" \
  --engram-config '{"cpu_offload": true}' \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_NUM_TOKENS},\"index_share_for_mtp_iteration\":true}" \
  "$@" \
  >> "$LOG_FILE" 2>&1
