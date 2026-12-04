#!/usr/bin/env bash
# ARM-native, user-local build. Uses copied existing model assets, never downloads weights.
set -euo pipefail
cd "$(dirname "$0")/../../.."
[[ "$(uname -m)" == aarch64 ]] || { echo 'Run only on Linux aarch64.' >&2; exit 1; }
TASK_ROOT="$PWD"
SOURCE="$TASK_ROOT/benchmarks/tts/vendor/kitten-tts-2-cpp"
PYTHON="$TASK_ROOT/benchmarks/tts/envs/arm-cpp/bin/python"
CMAKE="$TASK_ROOT/benchmarks/tts/envs/arm-cpp/bin/cmake"
NINJA="$TASK_ROOT/benchmarks/tts/envs/arm-cpp/bin/ninja"
command -v "${CXX:-c++}" >/dev/null || { echo 'C++ compiler missing; no system package installation attempted.' >&2; exit 1; }
[[ -x "$PYTHON" && -x "$CMAKE" && -x "$NINJA" ]] || { echo 'Run setup_arm_kitten.sh cpp first.' >&2; exit 1; }
mkdir -p "$SOURCE"
if [[ ! -d "$SOURCE/.git" ]]; then
    git -C "$SOURCE" init
    git -C "$SOURCE" remote add origin https://github.com/KittenML/kitten-tts-2-cpp.git
fi
git -C "$SOURCE" fetch --depth 1 origin 2b9912e72245f5597c664d2be44a6e7ba0a3f293
git -C "$SOURCE" checkout --detach 2b9912e72245f5597c664d2be44a6e7ba0a3f293
git -C "$SOURCE" submodule update --init --depth 1 vendor/kitten-text-processing
"$PYTHON" benchmarks/tts/scripts/prepare_kitten_cpp_resident.py
TORCH_PREFIX="$("$PYTHON" -c 'import torch; print(torch.utils.cmake_prefix_path)')"
# No curl is needed: upstream bundles cpp-httplib. Disable optional TLS because
# all model assets are copied locally and --assets/--offline is used at runtime.
"$CMAKE" -S "$SOURCE" -B "$SOURCE/build-arm" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_STANDARD=20 -DCMAKE_CXX_STANDARD_REQUIRED=ON \
  -DGGML_CUDA=OFF -DGGML_METAL=OFF -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_KITTEN_TTS=ON -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DPython3_EXECUTABLE="$PYTHON" -DCMAKE_PREFIX_PATH="$TORCH_PREFIX"
# Board has no heatsink: default one compilation worker; root coordinates thermal
# monitoring and optional taskset affinity before invoking this script.
"$CMAKE" --build "$SOURCE/build-arm" --target kitten-tts-resident -j "${JOBS:-1}"
echo 'ARM resident host built; no model weights loaded and no inference executed.'
