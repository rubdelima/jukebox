#!/usr/bin/env bash
# ARM-only minimal environments. No sudo, model download, compilation or inference.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ "$(uname -m)" == aarch64 ]] || { echo 'Run only on Linux aarch64.' >&2; exit 1; }
command -v uv >/dev/null || { echo 'uv must already be installed for this user.' >&2; exit 1; }
MODE="${1:-mini}"
case "$MODE" in
  mini)
    ENV=benchmarks/tts/envs/arm-mini
    uv venv --python 3.12 "$ENV"
    # PT only: no Torch, CUDA, spaCy, EnglishBART or full x86 dependency freeze.
    uv pip install --python "$ENV/bin/python" 'numpy==2.2.6' 'onnxruntime==1.32.0' \
      'soundfile==0.13.1' 'psutil==7.2.2' 'huggingface-hub==0.36.0' \
      'misaki==0.9.4' 'phonemizer==3.6.0' 'espeakng-loader==0.2.4'
    uv pip install --python "$ENV/bin/python" --no-deps \
      'kittenml @ git+https://github.com/KittenML/KittenTTS.git@c9b069436628a030165135e2d2570c210e3c74aa'
    ;;
  cpp)
    ENV=benchmarks/tts/envs/arm-cpp
    command -v "${CXX:-c++}" >/dev/null || { echo 'A C++20 compiler is required; none was found. No system packages installed.' >&2; exit 1; }
    uv venv --python 3.12 "$ENV"
    uv pip install --python "$ENV/bin/python" 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python "$ENV/bin/python" 'numpy==2.2.6' 'soundfile==0.13.1' 'psutil==7.2.2' \
      'cmake==3.31.6' 'ninja==1.11.1.4'
    ;;
  *) echo 'Usage: setup_arm_kitten.sh mini|cpp' >&2; exit 1 ;;
esac
mkdir -p benchmarks/tts/research/arm
uv pip freeze --python "$ENV/bin/python" > "benchmarks/tts/research/arm/${MODE}-installed.txt"
echo 'Environment prepared. No model downloaded/loaded and no inference executed.'
