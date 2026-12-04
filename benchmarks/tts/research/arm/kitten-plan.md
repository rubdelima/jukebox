# Kitten ARM preparation

Scope: copy these local files after the requested Git push, then prepare the Orange Pi locally. These recipes perform no SSH and never download model weights. Configs are relative to the repository root, with fixed Portuguese voices Rafael (Mini) and PortugueseGrandpaFarm (Ternary). The trial is PT-only: the unchanged 20-word BASE text, two CPU threads pinned by the coordinator to cores 6 and 7, three measured warm repetitions. Mini uses one warmup; native C++ uses two. Root coordinates temperature monitoring and stops at 80°C.

1. Copy files listed in `benchmarks/tts/research/arm/kitten-assets.txt`, preserving repository-relative paths. SHA256 and byte counts are in `kitten-assets.json`. This excludes x86 binaries, Python environments, CUDA, English frontend assets, and unused model variants. Keep the four Ternary files together: its decoder and conditioning are a matched export. No new model download is needed.
2. Run `bash benchmarks/tts/scripts/setup_arm_kitten.sh mini`. This installs only the Portuguese ONNX frontend/runtime requirements into `envs/arm-mini`, plus the pinned official Python source without its unrelated full dependency set. It does not install Torch or spaCy.
3. Run `bash benchmarks/tts/scripts/setup_arm_kitten.sh cpp`. CPU Torch 2.8 supplies LibTorch; CMake and Ninja have pinned aarch64 wheels, installed without sudo into `envs/arm-cpp`. An existing C++20 compiler is required.
4. Run `JOBS=1 bash benchmarks/tts/scripts/build_kitten_cpp_arm.sh` under the coordinator's temperature monitoring. This builds the same resident host and pinned native model code on ARM. Source and normalizer are fetched at pinned commits; model weights are never fetched. CMake uses the installed user-local Ninja, CPU LibTorch, and `LLAMA_OPENSSL=OFF` because assets are local/offline. No libcurl development package is required: upstream uses bundled cpp-httplib. Missing SSL headers therefore require no sudo or inference-code changes.
5. Root runs the serialized existing worker with `configs/arm/kitten-2-mini.json` or `configs/arm/kitten-2-ternary-cpp.json`, selecting only `language=pt-br`, `scenario_id=BASE`, neutral delivery, and the prescribed warmups/repeats. `taskset -c 6,7` on the worker is inherited by the native child. Do not use the full bilingual/scenario matrix for this trial.

The PT-only Mini path avoids the lazy English G2P branch entirely. Source-level inspection confirms the frontend creates G2P per requested language; no English BART/spaCy model is loaded. The Mini INT4 graph still uses float32 arithmetic after dequantization. The native Ternary host remains batch-only: TTFA is unmeasured, and worker elapsed time includes normalization, generation, IPC and temporary original float32 WAV reads. The host loads weights once before READY and keeps them across requests. No hidden inference warmup occurs during load.

ARM kernel caveat: `ggml-cpu/arch-fallback.h` aliases `ggml_vec_dot_tq2_1_q8_K_generic` to `ggml_vec_dot_tq2_1_q8_K` for non-x86 targets. The generic implementation is in `ggml-cpu/quants.c`; x86 has the specialized AVX2/VNNI path. There is no TQ2_1-specific implementation in `arch/arm/quants.c`. Therefore ARM uses the documented portable fallback; x86 acceleration must not be extrapolated to the board.

Evidence:

- Official source pinned at `KittenML/KittenTTS@c9b069436628a030165135e2d2570c210e3c74aa`.
- Native fork pinned at `KittenML/kitten-tts-2-cpp@2b9912e72245f5597c664d2be44a6e7ba0a3f293`, normalizer submodule `1988d61ca82d51ad11cb4a541ac61e1f46677eb4`.
- CPU Torch 2.8.0+cpu CPython3.12 manylinux2_28 aarch64 wheel exists on the official PyTorch CPU index. SHA256: `610f600c102386e581327d5efc18c0d6edecb9820b4140d26163354a99cd800d`.
- PyPI ORT1.32.0 and espeakng-loader0.2.4 offer CPython3.12/aarch64 and py3/aarch64 manylinux2_28 wheels. Target glibc must be at least 2.28.
- PyPI CMake3.31.6 and Ninja1.11.1.4 offer manylinux2_17 aarch64 wheels.

Preparation status: local recipes, config and transfer manifest only. No SSH, ARM compilation, package installation, model loading or inference was performed by this agent during preparation.
