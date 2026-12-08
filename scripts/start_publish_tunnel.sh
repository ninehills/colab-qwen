#!/usr/bin/env bash
# Publish local inference endpoint (default http://127.0.0.1:8710) over public HTTPS via Cloudflare Quick Tunnel.
# Always ensure the upstream inference server has API key authentication enabled before exposing it publicly.
set -euo pipefail

DEPLOY_DIR="${DEPLOY_DIR:-/content/qwen4-deploy}"
CLOUDFLARED_BIN="${CLOUDFLARED_BIN:-${DEPLOY_DIR}/bin/cloudflared}"
TARGET_URL="${TARGET_URL:-http://127.0.0.1:8710}"
LOG_FILE="${LOG_FILE:-${DEPLOY_DIR}/logs/cloudflared.log}"
LOG_LEVEL="${LOG_LEVEL:-info}"

if [ ! -x "$CLOUDFLARED_BIN" ]; then
  if command -v cloudflared >/dev/null 2>&1; then
    CLOUDFLARED_BIN="$(command -v cloudflared)"
  else
    echo "ERROR: cloudflared binary not found or not executable: $CLOUDFLARED_BIN" >&2
    exit 1
  fi
fi

mkdir -p "$(dirname "$LOG_FILE")"

exec "$CLOUDFLARED_BIN" tunnel \
  --url "$TARGET_URL" \
  --no-autoupdate \
  --logfile "$LOG_FILE" \
  --loglevel "$LOG_LEVEL" \
  "$@"
