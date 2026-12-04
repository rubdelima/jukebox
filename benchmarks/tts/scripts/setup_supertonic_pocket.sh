#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
uv venv --python 3.12 benchmarks/tts/envs/supertonic3
uv pip install --python benchmarks/tts/envs/supertonic3/bin/python -r benchmarks/tts/configs/supertonic3-lock.txt
uv venv --python 3.12 benchmarks/tts/envs/pocket
uv pip install --python benchmarks/tts/envs/pocket/bin/python 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
uv pip install --python benchmarks/tts/envs/pocket/bin/python -r benchmarks/tts/configs/pocket-lock.txt
benchmarks/tts/envs/pocket/bin/python benchmarks/tts/scripts/prepare_supertonic_pocket.py --include-24l
