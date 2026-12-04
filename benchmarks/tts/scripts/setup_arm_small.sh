#!/usr/bin/env bash
# CPU ARM64 environments + local configuration only. Never starts inference.
set -euo pipefail
TASK_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$TASK_ROOT"
MODEL_ROOT="$TASK_ROOT/benchmarks/tts/models"
SELECTED=all
OUTPUT_DIR="$TASK_ROOT/benchmarks/tts/configs/arm"
while (($#)); do
    case "$1" in
        --model-dir) MODEL_ROOT="$2"; shift 2 ;;
        --only) SELECTED="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        *) echo "Usage: $0 [--model-dir ROOT] [--output-dir ROOT] [--only all|supertonic3|pocket]" >&2; exit 2 ;;
    esac
done
case "$SELECTED" in all|supertonic3|pocket) ;; *) echo "Invalid --only value" >&2; exit 2 ;; esac
if [[ "$(uname -m)" != aarch64 && "$(uname -m)" != arm64 ]]; then
    echo "This recipe targets Linux ARM64; no environment changed." >&2; exit 2
fi
python3 - <<'PY'
import platform
name, version = platform.libc_ver()
if platform.system() != 'Linux' or name != 'glibc' or tuple(int(v) for v in version.split('.')[:2]) < (2, 28):
    raise SystemExit('Requires Linux ARM64 with glibc >=2.28 for the pinned ORT/Torch wheels')
PY
# This is a standalone uv environment. Do not use uv sync/default project groups.
uv python install 3.12
if [[ "$SELECTED" == all || "$SELECTED" == supertonic3 ]]; then
    uv venv --python 3.12 benchmarks/tts/envs/arm-supertonic3
    uv pip install --python benchmarks/tts/envs/arm-supertonic3/bin/python \
        -r benchmarks/tts/configs/arm-supertonic3-requirements.txt
    CONFIG_PYTHON="$TASK_ROOT/benchmarks/tts/envs/arm-supertonic3/bin/python"
fi
if [[ "$SELECTED" == all || "$SELECTED" == pocket ]]; then
    uv venv --python 3.12 benchmarks/tts/envs/arm-pocket
    uv pip install --python benchmarks/tts/envs/arm-pocket/bin/python \
        'torch==2.8.0' --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python benchmarks/tts/envs/arm-pocket/bin/python \
        -r benchmarks/tts/configs/arm-pocket-requirements.txt
    CONFIG_PYTHON="$TASK_ROOT/benchmarks/tts/envs/arm-pocket/bin/python"
fi
"$CONFIG_PYTHON" benchmarks/tts/scripts/setup_arm_small.py --project-root "$TASK_ROOT" \
    --model-dir "$MODEL_ROOT" --output-dir "$OUTPUT_DIR" --only "$SELECTED" --verify-sha256
