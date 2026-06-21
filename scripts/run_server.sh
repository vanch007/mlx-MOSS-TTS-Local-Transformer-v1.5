#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/Users/vanch/mlx-audio/.venv/bin/python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7860}"
MODEL="${MODEL:-models/MOSS-TTS-Local-Transformer-v1.5}"

env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    -u NO_PROXY -u no_proxy \
    PYTHONPATH=src "$PYTHON" -m mlx_moss_tts_local.server \
      --model "$MODEL" \
      --host "$HOST" \
      --port "$PORT"
