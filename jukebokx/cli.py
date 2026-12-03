"""One-shot local speech and a persistent HTTP client. Audio uses RAM and stdin pipes."""
import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from urllib.parse import urlparse
from pathlib import Path

import httpx

from jukebokx.controls import list_controls, validate_instruct, validate_text
from jukebokx.voice import SpeechRequest, VoiceEngine


def runtime_options(parser, optional=False):
    # Online options are unspecified until supplied: an existing server's settings remain in force.
    default = None if optional else os.getenv("JUKEBOKX_DEVICE", "auto")
    parser.add_argument("--device", default=default, help="Model device at startup: auto, cuda:0 or cpu.")
    parser.add_argument("--model", default=None if optional else os.getenv("JUKEBOKX_MODEL", "k2-fsa/OmniVoice"),
                        help="Hugging Face model ID or compatible local directory.")
    parser.add_argument("--quantization", choices=["none", "int8", "int4"],
                        default=None if optional else os.getenv("JUKEBOKX_QUANTIZATION", "none"),
                        help="Startup quantization: CPU int8 = Torch dynamic; CUDA int8/int4 = bitsandbytes. CPU int4 is unavailable.")
    parser.add_argument("--threads", type=int, default=None if optional else os.getenv("JUKEBOKX_THREADS"),
                        help="CPU inference threads; ARM64 defaults to 2. Set at startup.")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"],
                        default=None if optional else os.getenv("JUKEBOKX_DTYPE", "auto"),
                        help="Startup compute/non-quantized dtype. auto: float16 on CUDA, float32 on CPU.")


def speech_parser(prog, online=False):
    parser = argparse.ArgumentParser(prog=prog, description=(
        "Generate and play speech through a persistent local API (auto-starts on first call)." if online else
        "Load OmniVoice, generate and play one utterance, release the model, then exit."),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("text", nargs="?", help="Text to speak, including supported inline tags.")
    parser.add_argument("--language", default="pt", help="Language code or name.")
    parser.add_argument("--instruct", help='Comma-separated speaker attributes, e.g. "female, young adult, low pitch".')
    parser.add_argument("--speed", type=float, default=1.0, help="Speaking rate: >1 faster; <1 slower (0.5–2.0).")
    parser.add_argument("--num-step", "--num_step", type=int, default=16, help="Diffusion steps (4–64). Service default: 16 for latency; upstream default: 32.")
    parser.add_argument("--seed", type=int, default=42, help="Torch sampling seed; -1 uses random sampling. Wrapper control.")
    parser.add_argument("--stabilize-voice", action=argparse.BooleanOptionalAction, default=True,
                        help="Reuse a generated in-memory voice reference for Portuguese. Wrapper control; first call prepares it.")
    advanced = parser.add_argument_group("native generation controls")
    advanced.add_argument("--duration", type=float, help="Target audio duration in seconds; overrides --speed (0–60).")
    advanced.add_argument("--guidance-scale", type=float, default=2.0, help="Classifier-free guidance scale (0–10).")
    advanced.add_argument("--t-shift", type=float, default=0.1, help="Noise schedule shift (0–1, exclusive of 0).")
    advanced.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=True, help="Upstream audio denoising control.")
    advanced.add_argument("--postprocess-output", action=argparse.BooleanOptionalAction, default=True, help="Trim silence and postprocess audio; may shorten --duration.")
    advanced.add_argument("--layer-penalty-factor", type=float, default=5.0, help="Layer selection penalty (0–100).")
    advanced.add_argument("--position-temperature", type=float, default=5.0, help="Position selection temperature (0–100).")
    advanced.add_argument("--class-temperature", type=float, default=0.0, help="Token sampling temperature; 0 = greedy (0–10).")
    parser.add_argument("--list-attributes", "--list-voices", action="store_true", help="List real English instruct attributes and inline text tags, then exit.")
    parser.add_argument("--no-play", action="store_true", help="Generate and print metrics without playback or saving audio.")
    parser.add_argument("--player", choices=["ffplay", "aplay"], help="Playback executable; auto-detected by default.")
    runtime_options(parser, optional=online)
    if online:
        parser.add_argument("--url", default=os.getenv("JUKEBOKX_API_URL", "http://127.0.0.1:8765"), help="API URL. Default local API auto-starts; remote APIs must already be running.")
        parser.add_argument("--timeout", type=float, default=300, help="HTTP inference timeout in seconds (does not cancel server work).")
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--status", action="store_true", help="Print running API configuration without starting a server.")
        group.add_argument("--unload", action="store_true", help="Release the server model, keeping the API available.")
        group.add_argument("--stop", action="store_true", help="Stop an API started by voice-online/voice-server.")
        group.add_argument("--restart", action="store_true", help="Restart the local API with the requested startup settings.")
    return parser


def prepare(args):
    instruct = validate_instruct(args.instruct)
    return SpeechRequest(text=validate_text(args.text), language=args.language, instruct=instruct,
                         seed=None if args.seed == -1 else args.seed, stabilize_voice=args.stabilize_voice,
                         **{name: getattr(args, name) for name in (
                             "speed", "num_step", "duration", "guidance_scale", "t_shift", "denoise",
                             "postprocess_output", "layer_penalty_factor", "position_temperature", "class_temperature")})


def find_player(args):
    if args.no_play:
        return None
    candidates = [args.player] if args.player else ["ffplay", "aplay"]
    for player in candidates:
        if shutil.which(player):
            return player
    raise RuntimeError("No audio player found. Install ffmpeg (ffplay) or alsa-utils (aplay), or use --no-play.")


def play(wav, player):
    if player is None:
        return
    command = ([player, "-nodisp", "-autoexit", "-loglevel", "error", "-i", "pipe:0"]
               if player == "ffplay" else [player, "-q"])
    result = subprocess.run(command, input=wav, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode:
        raise RuntimeError(f"Playback failed: {result.stderr.decode(errors='replace').strip()}")


def prefer_cached_hub(model_id):
    """Avoid remote optional-kernel checks for a fully cached official installation."""
    if "HF_HUB_OFFLINE" in os.environ or model_id != "k2-fsa/OmniVoice":
        return
    home = Path(os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface")))
    hub = Path(os.getenv("HF_HUB_CACHE", str(home / "hub")))
    repository = hub / "models--k2-fsa--OmniVoice"
    ref = repository / "refs/main"
    if not ref.is_file():
        return
    snapshot = repository / "snapshots" / ref.read_text().strip()
    required = ["config.json", "model.safetensors", "tokenizer.json", "audio_tokenizer/model.safetensors"]
    if not all((snapshot / name).is_file() for name in required):
        return
    import importlib.util
    if os.getenv("USE_HUB_KERNELS", "1") != "0" and importlib.util.find_spec("kernels") is not None:
        if not all((hub / ("kernels--kernels-community--" + name)).is_dir()
                   for name in ["activation", "rotary", "liger-kernels"]):
            return
    os.environ["HF_HUB_OFFLINE"] = "1"


def quiet_loading(model_id=None, device=None):
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    logging.getLogger("kernels").setLevel(logging.ERROR)
    import platform
    if device == "cpu" or (platform.system() == "Linux" and platform.machine() == "aarch64"):
        os.environ.setdefault("USE_HUB_KERNELS", "0")
    prefer_cached_hub(model_id or os.getenv("JUKEBOKX_MODEL", "k2-fsa/OmniVoice"))


def print_request(request):
    print(json.dumps(request.model_dump(), ensure_ascii=False), flush=True)


def local_main(argv=None):
    parser = speech_parser("voice")
    args = parser.parse_args(argv)
    if args.list_attributes:
        list_controls()
        return 0
    if not args.text:
        parser.error("text is required; example: uv run voice 'Hello' --instruct 'female, low pitch'")
    engine = None
    try:
        request = prepare(args)
        player = find_player(args)
        quiet_loading(args.model, args.device)
        engine = VoiceEngine(model_id=args.model, device=args.device,
                             quantization=args.quantization, dtype=args.dtype, threads=args.threads)
        print(f"Loading model (quantization={engine.quantization}, dtype={engine.dtype}, device={engine.device})…", flush=True)
        print_request(request)
        wav, metrics = engine.synthesize(request)
        print(json.dumps(metrics), flush=True)
        play(wav, player)
        del wav
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        if engine is not None:
            engine.unload()


def headers():
    token = os.getenv("JUKEBOKX_API_KEY", "")
    return {"Authorization": f"Bearer {token}"} if token else {}


def check(response):
    if response.is_error:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"API HTTP {response.status_code}: {detail}")
    return response


def get_status(client):
    return check(client.get("/health")).json()


def local_address(url):
    parts = urlparse(url)
    return parts.scheme == "http" and parts.hostname == "127.0.0.1" and parts.path in {"", "/"}


def stop_server(client):
    response = client.post("/server/shutdown")
    if response.status_code == 404:
        raise RuntimeError("This API does not support managed shutdown. Stop its foreground process with Ctrl+C.")
    check(response)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        try:
            client.get("/health")
        except httpx.ConnectError:
            return
        time.sleep(0.1)
    raise RuntimeError("Server did not stop; an inference may still be running.")


def start_server(args, client):
    if not local_address(args.url):
        raise RuntimeError("Remote API is unavailable. Start it on the remote host; auto-start only supports http://127.0.0.1:PORT.")
    port = urlparse(args.url).port or 80
    command = [sys.executable, "-m", "jukebokx.cli", "serve", "--host", "127.0.0.1", "--port", str(port)]
    for name in ["device", "model", "quantization", "dtype", "threads"]:
        value = getattr(args, name)
        if value is not None:
            command.extend([f"--{name}", str(value)])
    process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    deadline = time.monotonic() + 15
    print(f"Starting persistent API at {args.url}…", flush=True)
    while time.monotonic() < deadline:
        try:
            status = get_status(client)
            return status
        except httpx.ConnectError:
            if process.poll() is not None:
                raise RuntimeError("API failed to start. Run uv run voice-server to see the startup error.")
            time.sleep(0.1)
    process.terminate()
    raise RuntimeError("API startup timed out. Run uv run voice-server to diagnose.")


def match_config(args, status):
    for option, key in [("quantization", "quantization"), ("dtype", "dtype"), ("model", "model"), ("device", "device"), ("threads", "threads")]:
        requested = getattr(args, option, None)
        # An automatic device resolves to a concrete device after loading.
        if requested is not None and not (option == "device" and requested == "auto") and requested != status.get(key):
            raise RuntimeError(f"Running API has {option}={status.get(key)}, requested {requested}. Use --restart with the new startup options.")


def online_main(argv=None):
    parser = speech_parser("voice-online", online=True)
    args = parser.parse_args(argv)
    if args.list_attributes:
        list_controls()
        return 0
    control = args.status or args.unload or args.stop
    if not args.text and not control and not args.restart:
        parser.error("text is required, or use --status / --unload / --stop / --list-attributes")
    try:
        request = prepare(args) if args.text else None
        player = find_player(args) if request else None
        with httpx.Client(base_url=args.url.rstrip("/"), headers=headers(), timeout=args.timeout, trust_env=False) as client:
            try:
                status = get_status(client)
            except httpx.ConnectError:
                if control:
                    if args.stop:
                        print("API is already stopped.")
                        return 0
                    raise RuntimeError("API is not running. Generate speech to start it.")
                status = start_server(args, client)
            else:
                if args.restart:
                    if not local_address(args.url):
                        raise RuntimeError("Restart is only supported for the local API.")
                    stop_server(client)
                    status = start_server(args, client)
            if args.stop:
                stop_server(client)
                print("API stopped; model released.")
                return 0
            if args.unload:
                print(json.dumps(check(client.post("/model/unload")).json(), indent=2))
                return 0
            match_config(args, status)
            print(json.dumps(status, indent=2), flush=True)
            if request is None:
                return 0
            print_request(request)
            print("Generating…", flush=True)
            response = check(client.post("/v1/audio/speech", json=request.model_dump()))
            if not response.headers.get("content-type", "").startswith("audio/wav") or response.content[:4] != b"RIFF":
                raise RuntimeError("API returned an invalid WAV response.")
            print(json.dumps({key: response.headers.get(key) for key in (
                "x-audio-duration", "x-generation-seconds", "x-rtf", "x-sample-rate",
                "x-voice-mode", "x-reference-seconds")}), flush=True)
            play(response.content, player)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. The online API keeps running; --stop shuts it down.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def server_main(argv=None):
    parser = argparse.ArgumentParser(prog="voice-server", description="Persistent OmniVoice API. Stop with Ctrl+C or voice-online --stop.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    runtime_options(parser)
    args = parser.parse_args(argv)
    quiet_loading(args.model, args.device)
    import uvicorn
    from jukebokx.api import create_app
    engine = VoiceEngine(model_id=args.model, device=args.device,
                         quantization=args.quantization, dtype=args.dtype, threads=args.threads)
    server = None
    app = create_app(engine, shutdown_callback=lambda: setattr(server, "should_exit", True))
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, workers=1, access_log=False))
    print(json.dumps(engine.status(), indent=2), flush=True)
    try:
        server.run()
    finally:
        engine.unload()
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        sys.exit(server_main(sys.argv[2:]))
    sys.exit(local_main())
