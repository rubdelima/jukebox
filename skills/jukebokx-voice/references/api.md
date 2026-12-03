# HTTP and CLI contract

Default API: `http://127.0.0.1:8765`. `voice-online` starts it automatically when the local
address is unavailable. With `--url`/`JUKEBOKX_API_URL`, a remote service must already exist;
loopback `http://127.0.0.1:PORT` can also auto-start on a different port. `voice-server`
provides a foreground server. HTTP JSON uses the following English field names.

## Speech request

`POST /v1/audio/speech`, `Content-Type: application/json`:

```json
{"text":"[laughter] Olá, tudo pronto!","language":"pt","instruct":"female, young adult, low pitch","speed":1.0,"num_step":32}
```

| JSON field | CLI option | Default | Project validation |
| --- | --- | --- | --- |
| `text` | positional text | required | 1–600 characters after stripping |
| `language` | `--language` | `pt` | 2–40 characters; valid native language code/name |
| `instruct` | `--instruct` | null | Up to 300 characters; see controls.md |
| `speed` | `--speed` | 1.0 | 0.5–2.0 |
| `num_step` | `--num-step` (or `--num_step`) | 16 | Integer 4–64 |
| `duration` | `--duration` | null | >0, ≤60 seconds; overrides speed |
| `guidance_scale` | `--guidance-scale` | 2.0 | 0–10 |
| `t_shift` | `--t-shift` | 0.1 | >0, ≤1 |
| `denoise` | `--denoise` / `--no-denoise` | true | Boolean |
| `postprocess_output` | `--postprocess-output` / `--no-postprocess-output` | true | Boolean |
| `layer_penalty_factor` | `--layer-penalty-factor` | 5.0 | 0–100 |
| `position_temperature` | `--position-temperature` | 5.0 | 0–100 |
| `class_temperature` | `--class-temperature` | 0.0 | 0–10 |

Two additional **wrapper** controls (not native generation keywords):

| Field | CLI | Default | Behavior |
| --- | --- | --- | --- |
| `seed` | `--seed` | 42 | Torch RNG seed, 0–4294967295; null disables seeding. CLI -1 maps to null. |
| `stabilize_voice` | `--stabilize-voice` / `--no-stabilize-voice` | true | For Portuguese, generate and reuse a RAM-only encoded reference instead of direct Voice Design. |

The reference sentence is generated with 32 steps and eager attention; target steps use the
requested `num_step` (default 16) and the original attention backend. References are keyed
by language/instruct/seed, bounded to eight entries, and cleared on unload. They are generated
only once per cache entry. This avoids the unstable short-form Portuguese Voice Design path
seen in the user's noise report, but does not guarantee every possible voice/style. Disabling
stabilization restores native Voice Design. User-provided reference files are not exposed.

Ranges are wrapper validation bounds, not claims about the upstream model's whole domain.
The CLI rejects unknown English instruct attributes, conflicts within an attribute category,
and unsupported bracket tags. The HTTP wrapper validates field shapes/ranges and forwards
the raw model text/instruct; an unsupported native control can fail during generation.

`num_step` controls iterative decoding work. `guidance_scale` controls classifier-free
guidance. `t_shift` changes the noise schedule. `denoise` requests cleaner speech through
the model's conditioning token; it is not a separate noise-removal service.
`postprocess_output` applies the native output cleanup, which may trim silence and make the
result shorter than `duration`. `layer_penalty_factor` affects codebook-layer unmasking
order. Position/token temperatures affect selection randomness; zero uses greedy selection
at that stage, not a guarantee of a globally deterministic speaker/waveform. For experiments,
change one input at a time and preserve the returned timings.

These are real native generation parameters; see
[upstream parameter reference](https://github.com/k2-fsa/OmniVoice/blob/4d5ed0f0621507e8aebd4560bde316549e85c553/docs/generation-parameters.md).
The wrapper does not accept user-supplied reference-audio cloning, `voice_clone_prompt`, text normalization,
batch lists, LoRA, chunk duration, pad/fade timing, FlashInfer configuration, or streaming.
Those upstream capabilities must not be presented as implemented HTTP/CLI options.
There is no `voice` ID, `quality` preset, `emotion` field, `output` path or `response_format`.

## Response and ephemeral client

Success is `audio/wav`, PCM16 mono. `Cache-Control: no-store` requests no response caching.
Headers: `X-Sample-Rate`, `X-Audio-Duration` (seconds), `X-Generation-Seconds`, `X-RTF`.
`X-Voice-Mode` is `generated_reference` or `voice_design`; `X-Reference-Seconds` isolates
reference preparation (0 when cached). RTF = generation time / output duration; a cold call includes model loading/downloads.
Do not assume a fixed sample rate. No retrieval ID, saved URL, or audio history is created.

```python
import os
import httpx

url = "http://127.0.0.1:8765"
token = os.getenv("JUKEBOKX_API_KEY", "")
headers = {"Authorization": f"Bearer {token}"} if token else {}
r = httpx.post(url + "/v1/audio/speech", headers=headers,
               json={"text": "[sigh] Vamos tentar outra vez.", "language": "pt",
                     "instruct": "male, low pitch", "num_step": 32}, timeout=300)
r.raise_for_status()
wav_bytes = r.content  # RAM only; play through stdin, not an output file.
```

For a notebook, `display(IPython.display.Audio(data=wav_bytes))` renders a native audio player;
clear its output before saving outside the configured Jupyter server. Do not depend on
ipywidgets rendering, which was not available in the user's editor.

## Lifecycle and authentication

| Request | Effect |
| --- | --- |
| `GET /health` | `model`, `device`, `quantization`, requested `dtype`, `resolved_dtype`, `quantized_linear_layers`, `quantized_embeddings`, `quantization_backend`, `threads`, `cached_voice_references`, `loaded`, `busy`; no loading |
| `POST /model/load` | Load using startup configuration |
| `POST /model/unload` | Release model and unused CUDA cache; retain configuration |
| `POST /server/shutdown` | Gracefully stop managed voice-server/auto-start API; not present in bare app |

`JUKEBOKX_API_KEY` on the server enables Bearer authentication for all operational routes.
The client reads the same environment variable. Do not print or store the secret in shell
examples, logs or responses. `--timeout` defaults to 300 seconds. Timeout does not cancel
in-flight work, and client Ctrl+C leaves the persistent server alive.

401: correct token. 409: current operation owns the model; check status and wait. 422: fix
payload. 503: model failed; inspect installation/cache/memory and foreground server output.
The CLI does not automatically repeat synthesis. `--status` never auto-starts the server;
`--stop` on an absent API is a harmless no-op. `--restart` only manages loopback CLI servers;
if a server lacks the shutdown endpoint, stop its foreground process with Ctrl+C.

For Orange Pi as a remote client, use an SSH tunnel or an already reachable authorized API.
The client plays sound on the Orange Pi. Model changes happen on the server, not the client.

CPU startup flags `--device cpu --quantization int8 --threads 2` select Torch dynamic
quantization, with oneDNN on ARM64, with QNNPACK fallback. These are not request fields. CPU INT8 uses FP32
activations/non-quantized components; INT4 remains CUDA-only. For slow board measurements,
`voice-online --timeout 900` allows a longer request but does not cancel work on timeout.
