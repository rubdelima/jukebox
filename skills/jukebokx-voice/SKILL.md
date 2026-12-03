---
name: jukebokx-voice
description: Generate and play temporary speech with the official k2-fsa/OmniVoice model in Jukebokx. Use for CLI or API inference, speaker attributes, inline vocalization tags, pronunciation controls, generation parameters, startup quantization, and model lifecycle.
---

# Jukebokx / official OmniVoice

Use `k2-fsa/OmniVoice`, not an unofficial mirror. This skill covers the project's CLI and
HTTP API plus the real input syntax of the pinned upstream implementation. It does not
claim that every upstream feature is exposed by this wrapper.

## Start with a working command

Run from the Jukebokx project directory. For repeated tests, use:

```bash
uv run voice-online "Olá! Vamos ouvir uma música?" --instruct "female, young adult, low pitch" --num-step 16
```

The first call starts a persistent loopback API if absent. It loads weights on first inference,
plays the result locally, and keeps the model loaded for subsequent commands. No server URL
is required. For a single process that loads, speaks, releases the model, and exits:

```bash
uv run voice "Olá! Vamos ouvir uma música?" --instruct "male, low pitch" --quantization none
```

Audio is WAV in RAM, piped to `ffplay` or `aplay`. Never save audio or introduce an output
path unless the user explicitly changes their no-saving requirement. `--no-play` generates
and reports timing without playing or saving. Do not use it when the user wants to hear speech.

## Choose real controls

There are no installed named voice IDs. `instruct` describes a speaker; omitted attributes
are filled by the model. With no `instruct`, it chooses a random speaker. Do not invent labels
such as `voice="automatic"` or `quality="balanced"` as if they were model parameters.
`num_step=32` is the upstream generation default; this service defaults to `16` for latency.
These are iteration counts, not distinct quality modes. More steps do not guarantee a better sample.

For the full speaker list, valid text tags, pronunciation, examples, and conflicts, read
[references/controls.md](references/controls.md). This reference is required before adding
expressive tags to user text. Use `uv run voice --list-attributes` for a terminal listing.

- Whisper is `--instruct "female, whisper"`; `[whisper]` is not a recognized text tag.
- Laughter is `[laughter]` inside the spoken text; `[laugh]` and `[laugth]` are not recognized.
- Select at most one attribute per category; combine different categories with commas.
- Keep attributes and literal inline tags in their exact supported English spelling.
- Preserve the user's spoken language in `text`; English CLI names do not require English speech.
- Voice Design does not provide a stable identity guarantee. Listen before judging accent,
  emotion, or successful realization of a tag. No perceptual evaluation is implied by HTTP 200.

## Portuguese reference stabilization

For Portuguese, default `stabilize_voice=true` creates a longer synthetic reference sentence
once using eager attention and seed 42, encodes it, and reuses the in-memory clone prompt for
subsequent requests with the same instruct/language/seed. Target decoding uses the original
attention backend. This replaced a confirmed failure where direct short-form Voice Design
returned non-speech noise for valid requests. No reference file is written or supplied by the user.
Up to eight encoded prompts are retained in RAM and cleared on unload. A new voice costs one
reference preparation; warm calls reuse it. This does not promise stability for every attribute.

`seed` and `stabilize_voice` are explicitly **wrapper controls**, not native `generate()` keywords.
The wrapper removes them before calling upstream. CLI `--seed -1` maps to JSON `seed=null`;
`--no-stabilize-voice` selects the original, unstable Voice Design path for comparisons.
Other languages currently keep their native generation path. Do not silently switch them to an
English reference. Use `X-Voice-Mode` / `X-Reference-Seconds` to identify what ran.

Never call WAV validity, HTTP 200, or exit code 0 a speech-quality check. A content regression
check is available as `uv run --with faster-whisper python scripts/verify_speech.py --asr-device cuda`.
ASR checks words, not naturalness or successful laughter realization. Listening is still needed.

## Initialization versus inference

`--quantization none|int8|int4`, `--dtype`, `--device`, `--threads`, and `--model` initialize the model.
They are not fields of the speech request. To change a running local API configuration:

```bash
uv run voice-online "Agora usando quatro bits." --instruct "female, low pitch" --quantization int4 --restart
uv run voice-online --status
```

A mismatch without `--restart` is an error, not permission to silently use the old mode.
INT4 uses NF4 with double quantization on CUDA. CUDA INT8/INT4 use bitsandbytes; CPU INT8
uses Torch dynamic quantization (oneDNN on ARM64, with QNNPACK fallback), including language-model embeddings.
The audio tokenizer remains floating point. CPU INT4 is not implemented. Neither backend
is RKNN/NPU acceleration. `none` still uses a floating-point dtype. See [references/quantization.md](references/quantization.md) before configuring or
comparing memory/precision modes.

For API payloads, all exposed generation fields and defaults, authentication, status/error
handling, remote use, and features not yet exposed, read
[references/api.md](references/api.md). The CLI's `--help` is also maintained with the code.

## Lifecycle and failure handling

```bash
uv run voice-online --status  # Shows configuration; does not start an absent API.
uv run voice-online --unload  # Releases model; API stays available.
uv run voice-online --stop    # Stops managed API and releases model.
```

Do not unload between utterances during repeated tests unless requested. `voice-server` runs
the API in the foreground for diagnostics; Ctrl+C shuts it down. Do not run a local one-shot
model and an online model simultaneously on a constrained GPU. CLI clients play sound on
the client machine, not on the server.

Correct invalid controls before retrying. For busy responses, wait and check `/health`; retry
at most once when free. A timeout or Ctrl+C in the client does not cancel server inference.
Do not automatically resubmit timed-out speech, which could duplicate work. Report a
persistent failure rather than looping. An auto-started server uses no log file; use
`uv run voice-server ...` in the foreground to inspect model exceptions when diagnosing.

## Ephemeral output

Do not use file-based media previews, `curl -o`, or export audio for convenience. Weights,
software, and the uv lockfile may live on disk; generated audio must stay in RAM/pipes.
A notebook's native audio output embeds bytes: use the project's Jupyter save hook or clear
outputs before saving. CLI playback avoids notebook embedding entirely. Clearing objects is
not a promise to securely erase RAM, swap, or browser caches.

Implementation is pinned to upstream commit `4d5ed0f0621507e8aebd4560bde316549e85c553`.
The official model ID resolves its own current weight revision; these are separate versions.

For local Orange Pi inference, use Python 3.12 and the ARM64 CPU lockfile branch:
`uv sync --python 3.12`, then `uv run voice-server --device cpu --quantization int8 --threads 2`.
The board can then call `voice-online` locally. A 4 GB board needs a small memory footprint;
prefer CPU INT8 for that test, and allow a long timeout. Do not describe a local CPU run as
a remote NVIDIA run or promise NVIDIA latency. The HTTP-client-only setup is an alternative,
not a prerequisite for using the board.
