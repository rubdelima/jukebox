#!/usr/bin/env bash
# Isolated pinned CUDA runtime; never mutates CPU or production environments.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
env_dir="$root/benchmarks/tts/.venvs/chatterbox-cuda"
uv venv --python 3.12 "$env_dir"
uv pip install --python "$env_dir/bin/python" 'torch==2.6.0+cu124' 'torchaudio==2.6.0+cu124' --index-url https://download.pytorch.org/whl/cu124
requirements="$(mktemp)"
trap 'rm -f "$requirements"' EXIT
sed '/^torch==/d; /^torchaudio==/d' "$root/benchmarks/tts/configs/chatterbox-installed.txt" > "$requirements"
uv pip install --python "$env_dir/bin/python" --no-deps -r "$requirements"
uv pip install --python "$env_dir/bin/python" nvidia-ml-py
uv pip freeze --python "$env_dir/bin/python" > "$root/benchmarks/tts/configs/chatterbox-cuda-installed.txt"
