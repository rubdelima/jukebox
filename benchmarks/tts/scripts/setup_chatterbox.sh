#!/usr/bin/env bash
# No synthesis or model initialization. Isolated CPU dependencies and pinned weights.
set -euo pipefail
root="$(cd "$(dirname "$0")/../../.." && pwd)"
env_dir="$root/benchmarks/tts/.venvs/chatterbox"
model_dir="$root/benchmarks/tts/models/chatterbox-v3"
uv venv --python 3.12 "$env_dir"
uv pip install --python "$env_dir/bin/python" 'torch==2.6.0+cpu' 'torchaudio==2.6.0+cpu' --index-url https://download.pytorch.org/whl/cpu
# Pin upstream Perth too; upstream Chatterbox itself refers to mutable master.
uv pip install --python "$env_dir/bin/python" \
  'numpy>=1.24,<2' librosa==0.11.0 s3tokenizer transformers==5.2.0 diffusers==0.29.0 \
  conformer==0.3.2 safetensors==0.5.3 spacy-pkuseg pykakasi==2.3.0 gradio==6.8.0 pyloudnorm omegaconf psutil==7.2.2 \
  'resemble-perth @ https://github.com/resemble-ai/Perth/archive/ff1c8ac55a976971245cdd53c18d6131ca00d993.tar.gz'
uv pip install --python "$env_dir/bin/python" --no-deps \
  'chatterbox-tts @ https://github.com/resemble-ai/chatterbox/archive/ab55923c27757c90cfcc407baa57dc25a7d25217.tar.gz'
uv pip freeze --python "$env_dir/bin/python" > "$root/benchmarks/tts/configs/chatterbox-installed.txt"
"$env_dir/bin/python" "$root/benchmarks/tts/scripts/prepare_chatterbox_text_assets.py"
"$env_dir/bin/python" - "$model_dir" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download('ResembleAI/chatterbox', revision='5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18',
                  local_dir=sys.argv[1], allow_patterns=['ve.pt', 't3_mtl23ls_v3.safetensors',
                  's3gen.pt', 'grapheme_mtl_merged_expanded_v1.json', 'conds.pt', 'Cangjie5_TC.json'])
PY
