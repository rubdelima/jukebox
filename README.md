# Jukebokx Voice — official OmniVoice

Uses the official **`k2-fsa/OmniVoice`** checkpoint and the upstream implementation pinned at
`4d5ed0f0621507e8aebd4560bde316549e85c553`. Generated audio stays in RAM and stdin pipes.

## Speak from the terminal

From this project directory:

```bash
uv run voice-online "Olá! Vamos ouvir uma música?" --instruct "female, young adult, low pitch"
```

This starts a local API automatically, generates the speech, plays it, and keeps the model
loaded for more tests. Run the command again with different text or parameters. No notebook,
manual URL, or separate server command is required. The API remains available after the
client exits. It does not retry failed synthesis automatically.

For a single process that releases the model and exits after playback:

```bash
uv run voice "Olá! Este é um teste." --instruct "male, low pitch"
```

Playback uses `ffplay` (from ffmpeg) or `aplay` (alsa-utils), both available on this machine.
No audio file is created. `--no-play` is available for inference-only timing tests.

## Portuguese speech stability

Direct Voice Design sometimes returned noise instead of Portuguese speech, despite a valid
WAV. The default now creates a longer Portuguese reference sentence once with eager attention
and a fixed Torch seed, encodes it into a voice-clone prompt, and reuses that prompt in RAM.
The requested text still uses SDPA decoding. The first request for a new voice includes
reference preparation; later requests reuse it. Up to eight voice references are kept in RAM
and all are released by `--unload` or `--stop`. No reference waveform or prompt is saved.

The service default is **16 steps** for latency (the upstream model default is 32). `--seed 42`
is the reproducible wrapper default. `--seed -1` requests random sampling. These seeds do not
guarantee identical output across hardware or versions. For original unanchored Voice Design,
use `--no-stabilize-voice`; this recreates the unstable path and is intended for comparisons.
Stabilization currently applies to Portuguese requests, not every supported model language.

## Real speaker controls and text tags

```bash
uv run voice --list-attributes
uv run voice-online "Vou falar baixinho." --instruct "female, whisper"
uv run voice-online "[laughter] Essa foi boa!" --instruct "male, young adult" --speed 1.1 --num-step 32
uv run voice-online "[sigh] Vamos tentar novamente." --instruct "female, low pitch"
```

`--list-voices` is an alias for `--list-attributes`; these are speaker attributes, not a bank
of named voice IDs. `instruct` accepts comma-separated values such as `female`, `young adult`,
`low pitch`, and `whisper`. Without it, the model chooses a random speaker.
`[laughter]` belongs in text; `[laugh]`, `[laugth]`, and `[whisper]` are not defined text tags.

All speaker attributes, all supported vocalization tags and pronunciation guidance:
[controls reference](skills/jukebokx-voice/references/controls.md).
There are no `automatic` voice or `balanced` quality model parameters. `--num-step` is the
actual number of generation iterations: service default **16**, upstream default **32**.
`--speed 1.0` is normal; `0.8` is slower; `1.2` is faster. Use a decimal point.

## Quantization at startup

```bash
uv run voice-online "Teste em quatro bits." --instruct "female, low pitch" --quantization int4
uv run voice-online "Outro teste na mesma API." --instruct "male, whisper"
```

If an API is already running with another configuration, explicitly restart it:

```bash
uv run voice-online "Agora em oito bits." --quantization int8 --dtype float16 --restart
uv run voice-online --status
```

Available options:

| Flag | Values / default |
| --- | --- |
| `--quantization` | `none` (default), `int8`, `int4` |
| `--dtype` | `auto` (default), `float16`, `bfloat16`, `float32` |
| `--device` | `auto` (default), `cuda:0`, `cpu` |
| `--threads` | CPU thread count; default 2 on ARM64 |
| `--model` | Official `k2-fsa/OmniVoice` by default, or compatible local directory |

On CUDA, INT8/INT4 use bitsandbytes. On CPU, INT8 uses Torch dynamic quantization
(oneDNN on ARM64, with QNNPACK fallback), including the language-model embeddings; CPU INT4 is not implemented. INT4 is NF4 with double quantization. Eligible Linear
weights are quantized; CPU INT8 additionally quantizes the language-model embeddings.
The separate audio tokenizer is not converted.
`none` means floating-point weights; `auto` dtype uses FP16 on CUDA and FP32 on CPU.
CPU INT8 is an ARM CPU implementation, not NPU/RKNN acceleration.
The API does not accept a quantization change in a speech payload. See
[quantization details](skills/jukebokx-voice/references/quantization.md).

## API lifecycle

```bash
uv run voice-online --unload  # Release weights; API stays alive.
uv run voice-online --stop    # Shut down the managed API and release weights.
```

For visible server diagnostics, instead of auto-starting:

```bash
uv run voice-server --quantization int4 --dtype float16 --device cuda:0
```

Stop this foreground server with Ctrl+C or `uv run voice-online --stop`. One model operation
runs at a time; a second request gets HTTP 409. Do not run a local `voice` model alongside a
loaded API on a constrained GPU. A client timeout does not cancel server work.

The default managed service listens on `127.0.0.1:8765`. An optional `--url` points the online
client to an existing remote API; it is not necessary for normal tests. Startup environment
variables: `JUKEBOKX_MODEL`, `JUKEBOKX_DEVICE`, `JUKEBOKX_QUANTIZATION`, `JUKEBOKX_DTYPE`, `JUKEBOKX_THREADS`.
`JUKEBOKX_API_KEY` enables Bearer authentication. `JUKEBOKX_API_URL` selects a client URL.
CLI help, errors, flags and JSON field names are English.

```bash
uv run voice --help
uv run voice-online --help
uv run voice-server --help
```

HTTP endpoints, every exposed generation field, defaults, validation and examples:
[API reference](skills/jukebokx-voice/references/api.md). OpenAPI: `http://127.0.0.1:8765/docs`.
This is a project-specific API, not the complete upstream OmniVoice API or an exact clone
of another provider's API. User-supplied reference-audio cloning is not exposed; the automatic Portuguese reference is internal.

## Installation and Orange Pi

`uv run` installs the project from `uv.lock` automatically. This project's default dependency
groups include inference and development/notebook tools. On Linux x86_64, torch and torchaudio
are pinned to 2.8.0 from the CUDA 12.8 wheel index. On Linux ARM64 they come from the
official CPU wheel index. `.python-version` selects Python 3.12; Python 3.14 is excluded.
The source archive pins the same OmniVoice commit while preventing its development-only
CUDA source configuration from overriding this project's ARM64 CPU selection. Model weights and the audio tokenizer are
cached separately on first use. For a complete cached official checkpoint and optional kernels,
the CLI prefers offline loading to avoid repeated Hub checks and HTTP 429 waits. Explicitly
set `HF_HUB_OFFLINE=0` to refresh/download, or `HF_HUB_OFFLINE=1` to force offline loading. Ensure the NVIDIA driver supports the installed build.

### Run locally on Orange Pi (ARM64)

```bash
git pull --ff-only
uv sync --python 3.12
taskset -c 6,7 uv run voice-server --device cpu --quantization int8 --threads 2
```

On the tested Orange Pi 4 Pro/A733, CPUs 6–7 are the faster Cortex-A76 cores;
`taskset` confines this server to those cores. Check topology before copying that affinity
to another board. Keep the server terminal open. In another terminal on the Orange Pi:

```bash
uv run voice-online "Olá! Estou rodando na Orange Pi." --instruct "female, low pitch" --timeout 900
```

The API and model both run on the board. On a 4 GB board, CPU INT8 reduces the transformer
weights and embeddings; the audio tokenizer remains floating point. The first Portuguese
request also prepares the in-memory voice reference. This CPU path is materially slower
than NVIDIA inference; measure cold and warm requests independently. No NPU backend is used.
`--timeout 900` allows a long CPU test and does not make inference faster.

The built-in `aplay` player uses the board's default ALSA output. Connect a speaker/headphones
to that output to hear the result. `--no-play` runs inference without playback or audio files.
No sudo package installation was needed for the Python setup or the existing aplay player.

### Orange Pi as an HTTP client (alternative)

For inference on an existing NVIDIA service instead of local inference:

```bash
uv run --no-default-groups voice-online "Olá pela Orange Pi." --url http://127.0.0.1:8765 --instruct "female"
```

This example expects a pre-existing SSH tunnel on the Orange Pi:

```bash
ssh -N -L 8765:127.0.0.1:8765 USER@NVIDIA_NOTEBOOK_IP
```

Playback happens on the client machine. Only this alternative uses the NVIDIA notebook.

## Notebook (optional)

```bash
uv run python -m ipykernel install --user --name jukebokx --display-name 'Python (Jukebokx)'
uv run jupyter lab --config=.jupyter/jupyter_server_config.py
```

Open `notebooks/01_omnivoice_lab.ipynb`. It calls the model directly and renders a native audio
output, without ipywidgets. Controls use the real English parameter names.
The configured Jupyter save hook removes outputs and widget state before saving. In another
editor, clear outputs before saving: a native notebook player embeds audio bytes in its output.
CLI use avoids that embedding. No audio export, temporary audio file, or history is created.
Weights and software stay in disk cache; RAM/swap is not securely erased by releasing objects.

## Agent skill and verification

[skills/jukebokx-voice/SKILL.md](skills/jukebokx-voice/SKILL.md) teaches agents speaker selection,
inline tags, pronunciation, generation controls, quantization, CLI/API calls and lifecycle.
Its references distinguish implemented wrapper features from native capabilities not exposed
here. The skill is linked in this machine's Codex skills directory and is readable by any agent.

```bash
uv run pytest -q
```

Tests use simulated audio to check request forwarding, validation, API reuse, playback through
stdin, no audio files, cleanup and lifecycle. Real synthesis has also been exercised on the
RTX 3050 Laptop 6 GB, including CUDA FP16, bitsandbytes INT8/INT4, and CLI playback. That is
functional validation, not an audio-quality comparison or an Orange Pi benchmark.

Validation on December 3, 2026: both INT8 and INT4 reported **196 quantized Linear layers**
after actual inference. Local CLI and online CLI playback both completed with the installed
ffplay player. The mode change was tested through `--restart`, and model release through
`--unload`/`--stop`. No audio from those tests was saved.

## Intelligibility regression check

The original WAV/HTTP tests did not establish intelligible speech. After the Portuguese fix,
real API outputs for the reported Pedrinho sentence, “Olá!”, and “Bom dia. Como você está hoje?”
were checked against a cached Whisper large-v3-turbo recognizer; the expected words were recovered.
Warm generation with CUDA FP16, no quantization, and 16 steps took approximately 0.78–0.99 s
in this small check. The user also confirmed that the corrected Pedrinho utterance sounded good.
This is not a general MOS/quality benchmark, a guarantee for all attributes, or validation of
every quantization mode's intelligibility. The first cold call took about 7 s including model
loading and reference preparation.

An optional content check, using a separately cached ASR checkpoint without saving audio:

```bash
uv run --with faster-whisper python scripts/verify_speech.py --asr-device cuda
```

This checker is a diagnostic, not a dependency loaded by normal inference. `--asr-device cpu`
avoids sharing CUDA memory when validating larger precision configurations.

### Orange Pi test status — December 3, 2026

The actual board was ARM64/A733 with 3.7 GiB RAM. Python 3.12.16, CPU torch
2.8.0+cpu and torchaudio 2.8.0 installed successfully; the official checkpoint downloaded.
The model loaded with 196 INT8 Linear layers and one quantized language embedding,
using approximately 2 GiB process RSS. The automated suite passed 31 tests locally.

The end-to-end board audio test was stopped: CPU sensors reported approximately
100–101 °C, both fast cores were at 416 MHz rather than their 2 GHz maximum, and
CPU cooling devices reported their maximum throttling states. The user confirmed no
heatsink or fan was installed. No completed board audio or intelligibility score was
obtained, and no audio was saved. The prolonged times must not be presented as a normal
performance benchmark of a cooled board. The voice process was stopped instead of
continuing heavy inference. Resume the local audio benchmark after cooling is addressed.

### Cooled Orange Pi retest — December 3, 2026

The user added an external fan. Starting CPU sensors were approximately 45–46 °C;
the observed test peak was about 65 °C, below the temporary watchdog's 80 °C cutoff.
The INT8 oneDNN server used two threads on CPUs 6–7. A complete 24 kHz WAV was returned
and playback via the board's default `aplay` device exited successfully. No audio was saved.

This was deliberately a **lightweight raw Voice Design test**, not the normal reference
stabilization path: `num_step=8`, `position_temperature=0`, `stabilize_voice=false`, `seed=42`,
`instruct="female, low pitch"`, CPU FP32 compute with INT8 transformer weights/embeddings.
For “Olá, Pedrinho. Como você está hoje?” the output duration was 2.28 s:

| Call | Reported generation time |
| --- | --- |
| First (includes model loading) | 46.6187 s |
| Second, model already loaded | 18.5454 s |

A cached Whisper recognizer on the notebook transcribed both board-generated outputs as
“Olá Pedrinho, como vocês estão hoje?”. This confirms recognizable speech, not exact
word-for-word fidelity or a perceptual quality score. Generation itself ran on the Orange Pi;
only the diagnostic recognition ran on NVIDIA. The normal 16-step/reference path has not
yet been timed to completion on the cooled board. Keep these limited results separate
from the earlier throttled run and from NVIDIA timings.

To reproduce this lightweight test while the fan is running:

```bash
uv run voice-online "Olá, Pedrinho. Como você está hoje?" --instruct "female, low pitch" --device cpu --quantization int8 --num-step 8 --position-temperature 0 --no-stabilize-voice
```
