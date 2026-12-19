#!/usr/bin/env bash
# Local CPU test launcher.
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8742}"
: "${LLM_API_KEY:?Set LLM_API_KEY in the environment}"
export LLM_API_URL="${LLM_API_URL:-https://api-llm-custom.ailab.infocepo.com/v1}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:--1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-5}" HF_HUB_OFFLINE=1
# CPU inference can starve the event loop (GIL); be lenient with pings.
exec "$HOME/venv/audio2audio-translate-next-py312/bin/python" -m uvicorn backend.main:app \
  --host 127.0.0.1 --port "$PORT" --ws-max-size 131072 --limit-concurrency 32 \
  --ws-ping-interval 30 --ws-ping-timeout 300