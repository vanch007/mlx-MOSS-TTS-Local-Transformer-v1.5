#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/Users/vanch/mlx-audio/.venv/bin/python}"

env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    -u NO_PROXY -u no_proxy \
    PYTHONPATH=src "$PYTHON" -m mlx_moss_tts_local.convert \
      --output-dir models/MOSS-TTS-Local-Transformer-v1.5
