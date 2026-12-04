#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
ENV=benchmarks/tts/envs/small-onnx
uv venv --python 3.12 "$ENV"
uv pip install --python "$ENV/bin/python" torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$ENV/bin/python" 'click==8.1.8' 'onnxruntime==1.32.0' 'kokoro-onnx==0.6.1' 'piper-tts==1.9.0' 'numpy==2.2.6' 'soundfile==0.13.1' 'psutil==7.2.2' 'transformers==4.57.6' 'misaki[en]==0.9.4' 'spacy==3.8.11' 'kitten-text-processing==0.1.0' 'huggingface-hub==0.36.0' scipy safetensors brotli num2words
# Deliberately omit Ternary-only torch audio/diffusers/s3tokenizer dependencies.
# Source pin is required because Tiny ONNX thread configuration is present here.
uv pip install --python "$ENV/bin/python" --no-deps 'kittenml @ git+https://github.com/KittenML/KittenTTS.git@c9b069436628a030165135e2d2570c210e3c74aa'
uv pip install --python "$ENV/bin/python" 'https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl'
uv pip freeze --python "$ENV/bin/python" > benchmarks/tts/research/small-models-installed.txt
"$ENV/bin/python" benchmarks/tts/scripts/download_small_models.py
