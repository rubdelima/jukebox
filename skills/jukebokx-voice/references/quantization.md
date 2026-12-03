# Model initialization and quantization

| Startup option | Meaning in this project |
| --- | --- |
| `--quantization none` | No weight quantization; floating-point execution. Default. |
| `--quantization int8` | bitsandbytes LLM.int8 Linear weights on NVIDIA CUDA. |
| `--quantization int4` | bitsandbytes 4-bit NF4 Linear weights, double quantization enabled. |
| `--dtype auto` | float16 on CUDA; float32 on CPU. Default. |
| `--dtype float16` | Explicit FP16 compute and non-quantized model dtype. |
| `--dtype bfloat16` | Explicit BF16; requires hardware support. |
| `--dtype float32` | Explicit FP32. |
| `--device auto` | CUDA when available, otherwise CPU. Default. |
| `--device cuda:0` | Require the first CUDA GPU. |
| `--device cpu` | CPU; this wrapper rejects INT8/INT4 on CPU. |
| `--model k2-fsa/OmniVoice` | Official checkpoint; default. |

`dtype` and weight quantization are different settings. In INT4, dtype also selects the
bitsandbytes compute dtype. Embeddings, modules excluded by Transformers, activations and
the separate audio tokenizer are not all converted to 4-bit. Do not claim that the complete
pipeline, downloaded files, or all VRAM usage are reduced by a fixed factor. No quantized
checkpoint is exported: weights are converted while loading. The tokenizer retains its
upstream loading behavior. The implementation uses Transformers
[BitsAndBytesConfig](https://huggingface.co/docs/transformers/main_classes/quantization).

## Local command

```bash
uv run voice "Um teste com quatro bits." --quantization int4 --dtype float16 --device cuda:0 --instruct "female, low pitch"
```

The process releases its model after playback. It does not change a running API's model.
Do not run it alongside a loaded online model when GPU memory is constrained.

## Persistent API

```bash
uv run voice-online "Primeiro teste em INT8." --quantization int8 --instruct "female"
uv run voice-online "Outro teste, usando o mesmo modelo." --instruct "male, whisper"
uv run voice-online "Agora em INT4." --quantization int4 --dtype float16 --restart --instruct "female"
uv run voice-online --status
```

The first command can start the local service. Subsequent commands inherit its initialized
configuration if no startup options are given. Explicit options must match the existing
configuration. `--restart` gracefully stops and starts the managed local service. The model
loads lazily on the next synthesis. Restart is not supported for remote hosts by the client.
`--unload` releases weights but preserves startup settings; it does not switch quantization.

For a foreground API with visible diagnostics:

```bash
uv run voice-server --quantization int4 --dtype float16 --device cuda:0
```

Stop it with Ctrl+C or `uv run voice-online --stop`. The shutdown HTTP route is only present
in the managed CLI server, not the bare `uvicorn jukebokx.api:app` app.

Environment equivalents, read at startup: `JUKEBOKX_QUANTIZATION`, `JUKEBOKX_DTYPE`,
`JUKEBOKX_DEVICE`, `JUKEBOKX_MODEL`. Explicit CLI options override those startup values.
These fields never belong in `POST /v1/audio/speech`.

## Compare modes honestly

Use the same text, instruct, number of steps and compute dtype, then record cold loading and
warm generation separately. Audio duration can differ across samples. Record CUDA allocated
memory and total process VRAM separately; neither is the other. Successful synthesis is not
a listening-quality comparison, and smaller weights are not a promise of lower latency.

CUDA INT8/INT4 synthesis was exercised on this project's RTX 3050 Laptop 6 GB. This does not
establish support on Orange Pi. For Orange Pi as a client, use
`uv run --no-default-groups voice-online ... --url http://HOST:8765` against an existing
service (prefer an SSH tunnel). Local ARM quantization requires a separate tested backend;
no RKNN/NPU or GGUF backend is implemented here. Never silently substitute CPU FP32 for a
requested unsupported quantization mode.

Portuguese reference stabilization is independent of quantization. Earlier INT8/INT4 runs
verified structural quantization and valid audio, not universal speech quality. Intelligibility
regression checks after the stability fix used `none` + CUDA FP16. Compare other modes by
listening and checking content; do not infer quality from the quantized layer count.
