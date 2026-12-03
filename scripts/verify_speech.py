"""Optional intelligibility regression check; no waveform is written to disk.

Run: uv run --with faster-whisper python scripts/verify_speech.py --asr-device cuda
Requires the API and a cached faster-whisper large-v3-turbo checkpoint.
This is an ASR content check, not a perceptual audio-quality score.
"""
import argparse
import io
import json
import os
import re
import unicodedata

import httpx
import soundfile as sf
from faster_whisper import WhisperModel
from scipy.signal import resample_poly
from math import gcd


def words(text):
    plain = unicodedata.normalize("NFKD", text.lower())
    return set(re.findall(r"[a-z]+", "".join(c for c in plain if not unicodedata.combining(c))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--asr-device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    token = os.getenv("JUKEBOKX_API_KEY", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    model = WhisperModel("large-v3-turbo", device=args.asr_device,
                         compute_type="int8_float16" if args.asr_device == "cuda" else "int8",
                         cpu_threads=4, local_files_only=True)
    cases = [
        ("Acorda pedrinho que hoje tem campeonato [laughter]", {"acorda", "pedrinho", "campeonato"}),
        ("Olá!", {"ola"}),
        ("Bom dia. Como você está hoje?", {"bom", "dia", "voce", "hoje"}),
    ]
    passed = True
    for text, expected in cases:
        response = httpx.post(args.url.rstrip("/") + "/v1/audio/speech", headers=headers,
                             json={"text": text, "language": "pt", "instruct": "female, low pitch"},
                             timeout=300)
        response.raise_for_status()
        waveform, sample_rate = sf.read(io.BytesIO(response.content), dtype="float32")
        factor = gcd(sample_rate, 16000)
        audio16 = resample_poly(waveform, 16000 // factor, sample_rate // factor)
        segments, _ = model.transcribe(audio16, language="pt", beam_size=1,
                                       vad_filter=False, condition_on_previous_text=False)
        transcript = " ".join(segment.text.strip() for segment in segments)
        success = expected <= words(transcript)
        passed = passed and success
        print(json.dumps({"input": text, "recognized": transcript, "content_check_passed": success,
                          "generation_seconds": response.headers.get("x-generation-seconds"),
                          "voice_mode": response.headers.get("x-voice-mode")}, ensure_ascii=False), flush=True)
        del waveform, audio16, response
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
