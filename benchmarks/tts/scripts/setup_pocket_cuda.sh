#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
uv venv --python 3.12 benchmarks/tts/envs/pocket-cuda
uv pip install --python benchmarks/tts/envs/pocket-cuda/bin/python 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python benchmarks/tts/envs/pocket-cuda/bin/python -r benchmarks/tts/configs/pocket-cuda-lock.txt
