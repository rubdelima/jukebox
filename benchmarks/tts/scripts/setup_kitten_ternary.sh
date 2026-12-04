#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
# Reuses installed CPU torch and ONNX environment; no other worker may be active.
ENV=benchmarks/tts/envs/small-onnx
uv pip install --python "$ENV/bin/python" torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$ENV/bin/python" 's3tokenizer==0.3.0' 'diffusers==0.35.1' 'librosa==0.11.0' 'einops==0.8.2' 'omegaconf==2.3.0' 'hydra-core==1.3.2' 'resemble-perth==1.0.1' 'pyloudnorm==0.1.1'
"$ENV/bin/python" benchmarks/tts/scripts/download_kitten_ternary.py
uv pip freeze --python "$ENV/bin/python" > benchmarks/tts/research/small-models-installed.txt
