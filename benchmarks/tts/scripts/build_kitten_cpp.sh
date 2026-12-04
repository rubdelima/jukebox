#!/usr/bin/env bash
# Explicitly schedule separately from model timing runs. No system install needed.
set -euo pipefail
cd "$(dirname "$0")/../../.."
TASK_ROOT="$PWD"
SOURCE="$TASK_ROOT/benchmarks/tts/vendor/kitten-tts-2-cpp"
PYTHON="$TASK_ROOT/benchmarks/tts/envs/small-onnx/bin/python"
mkdir -p "$SOURCE"
if [[ ! -d "$SOURCE/.git" ]]; then
    git -C "$SOURCE" init
    git -C "$SOURCE" remote add origin https://github.com/KittenML/kitten-tts-2-cpp.git
fi
git -C "$SOURCE" fetch --depth 1 origin 2b9912e72245f5597c664d2be44a6e7ba0a3f293
git -C "$SOURCE" checkout --detach 2b9912e72245f5597c664d2be44a6e7ba0a3f293
git -C "$SOURCE" submodule update --init --depth 1 vendor/kitten-text-processing
TORCH_PREFIX="$($PYTHON -c 'import torch; print(torch.utils.cmake_prefix_path)')"
cmake -S "$SOURCE" -B "$SOURCE/build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_STANDARD_REQUIRED=ON \
    -DGGML_CUDA=OFF -DGGML_METAL=OFF -DLLAMA_BUILD_KITTEN_TTS=ON \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DPython3_EXECUTABLE="$PYTHON" -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
cmake --build "$SOURCE/build" --target kitten-tts -j "${JOBS:-4}"
# Download-only is separate; no inference in this script.
"$SOURCE/build/bin/kitten-tts" --repo KittenML/kitten-tts-2 \
    --revision c93cb7c271baa51d9ae8204d5277988906f235a2 --decoder student_w4 \
    --cache-dir "$TASK_ROOT/benchmarks/tts/models/kitten-2-ternary-cpp" --download-only
"$PYTHON" "$TASK_ROOT/benchmarks/tts/scripts/prepare_kitten_cpp_resident.py"
cmake -S "$SOURCE" -B "$SOURCE/build"
cmake --build "$SOURCE/build" --target kitten-tts-resident -j "${JOBS:-4}"
