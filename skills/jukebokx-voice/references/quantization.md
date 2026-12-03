# Model initialization and quantization

| Startup option | Meaning in this project |
| --- | --- |
| `--quantization none` | No weight quantization; floating-point execution. Default. |
| `--quantization int8` | CUDA: bitsandbytes LLM.int8. CPU: Torch dynamic Linear INT8 plus weight-only embedding INT8. |
| `--quantization int4` | bitsandbytes 4-bit NF4 Linear weights, double quantization enabled. |
| `--dtype auto` | float16 on CUDA; float32 on CPU. Default. |
| `--dtype float16` | Explicit FP16 compute and non-quantized model dtype. |
| `--dtype bfloat16` | Explicit BF16; requires hardware support. |
| `--dtype float32` | Explicit FP32. |
| `--device auto` | CUDA when available, otherwise CPU. Default. |
| `--device cuda:0` | Require the first CUDA GPU. |
| `--device cpu` | CPU; supports none or INT8. INT4 is rejected. |
| `--threads 2` | CPU intra-op threads; ARM64 defaults to 2. |
| `--model k2-fsa/OmniVoice` | Official checkpoint; default. |

`dtype` and weight quantization are different settings. In INT4, dtype also selects the
bitsandbytes compute dtype. In CUDA modes, embeddings, modules excluded by Transformers, activations and
the separate audio tokenizer are not all converted to 4-bit. CPU INT8 does quantize the
language-model embeddings with a weight-only float-qparams configuration; its Linear
layers use dynamic INT8. It leaves the audio tokenizer and audio output heads floating point. Do not claim that the complete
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
`JUKEBOKX_DEVICE`, `JUKEBOKX_MODEL`, `JUKEBOKX_THREADS`. Explicit CLI options override those startup values.
These fields never belong in `POST /v1/audio/speech`.

## Compare modes honestly

Use the same text, instruct, number of steps and compute dtype, then record cold loading and
warm generation separately. Audio duration can differ across samples. Record CUDA allocated
memory and total process VRAM separately; neither is the other. Successful synthesis is not
a listening-quality comparison, and smaller weights are not a promise of lower latency.

CUDA INT8/INT4 synthesis was exercised on this project's RTX 3050 Laptop 6 GB. This does not
establish support on Orange Pi. For Orange Pi as a client, use
`uv run --no-default-groups voice-online ... --url http://HOST:8765` against an existing
service (prefer an SSH tunnel). Local ARM64 CPU INT8 now uses oneDNN (QNNPACK fallback) in the pinned PyTorch 2.8 build; it is not
NPU/RKNN or GGUF. Use Python 3.12, `--device cpu --quantization int8 --threads 2` on
the 4 GB Orange Pi. CPU INT8 requires dtype auto/float32; a requested float16/bfloat16
CPU INT8 configuration fails explicitly. Never silently substitute CPU FP32 for a
requested unsupported quantization mode.

Portuguese reference stabilization is independent of quantization. Earlier INT8/INT4 runs
verified structural quantization and valid audio, not universal speech quality. Intelligibility
regression checks after the stability fix used `none` + CUDA FP16. Compare other modes by
listening and checking content; do not infer quality from the quantized layer count.

The QNNPACK embedding operator requires contiguous token indices, unlike floating-point
Embedding. This implementation makes the strided input_ids[:, 0, :] view contiguous before
that operator; do not remove that adapter when updating quantization. The CPU model uses
native PyTorch operations rather than optional Hub-downloaded accelerator kernels.

On the tested A733 board, a representative warm INT8 Linear benchmark was 0.355 s
with QNNPACK versus 0.079 s with oneDNN (same two little cores and matrix shape). This
justifies the current oneDNN preference; it is not an end-to-end speedup claim. CPUs 6–7
were verified as the faster Cortex-A76 cores, so the measured server was launched with
`taskset -c 6,7`. Do not assume those CPU IDs on other boards.

Current Orange Pi handoff: the December 3 hardware test reached reported CPU temperatures
around 100–101 °C, 416 MHz fast-core clocks, and maximum thermal cooling states. The
user confirmed that the board had no heatsink or fan. The voice server was stopped; do not
resume a sustained benchmark on that board until the cooling issue is addressed. Python
and the CPU checkpoint are installed, but no completed board speech-quality result was
obtained. Do not generalize the throttled timings to normal cooled-board performance.

Subsequent retest: the user added an external fan, so the previous thermal block was
resolved for a monitored lightweight test. CPU sensors began around 45–46 °C and peaked
around 65 °C. CPU INT8/oneDNN, two fast cores and two threads produced 2.28 s of audio in
46.6187 s cold and 18.5454 s warm. Controls were 8 steps, position temperature 0, seed 42
and stabilization disabled. ASR found recognizable speech with a singular/plural difference;
board ALSA playback exited successfully. This does not validate the reference-stabilized
path or guarantee the same quality for other text/tags. Do not describe the current setup
as never having generated audio: it has now returned complete board-generated WAVs.
