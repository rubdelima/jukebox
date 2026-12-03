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
uv run voice-online "Olá! Vamos ouvir uma música?" --instruct "female, young adult, low pitch" --num-step 32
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
`num_step=32` is the upstream generation default; the CLI uses it too. `16` is a faster
alternative, not a distinct quality mode. More steps do not guarantee a better sample.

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

## Initialization versus inference

`--quantization none|int8|int4`, `--dtype`, `--device`, and `--model` initialize the model.
They are not fields of the speech request. To change a running local API configuration:

```bash
uv run voice-online "Agora usando quatro bits." --instruct "female, low pitch" --quantization int4 --restart
uv run voice-online --status
```

A mismatch without `--restart` is an error, not permission to silently use the old mode.
INT4 uses NF4 with double quantization. INT8/INT4 in this project use bitsandbytes on NVIDIA
CUDA and quantize the speech transformer's eligible Linear weights, not the separate audio
tokenizer. They are not RKNN/GGUF/Orange Pi quantization. `none` still uses a floating-point
dtype. See [references/quantization.md](references/quantization.md) before configuring or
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
