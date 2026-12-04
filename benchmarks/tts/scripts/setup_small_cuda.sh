#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
ENV=benchmarks/tts/envs/small-cuda
uv venv --python 3.12 "$ENV"
uv pip install --python "$ENV/bin/python" torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
benchmarks/tts/envs/small-onnx/bin/python - <<'PY'
from pathlib import Path
source=Path('benchmarks/tts/research/small-models-installed.txt').read_text().splitlines()
excluded=('torch==','torchaudio==','onnxruntime==')
Path('benchmarks/tts/research/small-cuda-base-requirements.txt').write_text('\n'.join(line for line in source if not line.startswith(excluded))+'\n')
PY
uv pip install --python "$ENV/bin/python" --no-deps -r benchmarks/tts/research/small-cuda-base-requirements.txt
uv pip install --python "$ENV/bin/python" 'onnxruntime-gpu==1.26.0' 'nvidia-ml-py==13.615.71'
uv pip freeze --python "$ENV/bin/python" > benchmarks/tts/research/small-cuda-installed.txt
"$ENV/bin/python" benchmarks/tts/scripts/download_kitten_fp32.py
