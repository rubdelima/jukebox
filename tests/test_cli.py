import io
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import soundfile as sf

from jukebokx import cli
from jukebokx.controls import validate_instruct, validate_text
from jukebokx.voice import SpeechRequest, VoiceEngine


def wav_bytes():
    buffer = io.BytesIO()
    sf.write(buffer, np.zeros(2400), 24000, format="WAV")
    return buffer.getvalue()


def test_local_forwards_real_parameters_and_releases_model(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = {}
    class Engine:
        def __init__(self, **kwargs):
            calls["startup"] = kwargs
            self.quantization, self.dtype, self.device = "int4", "float16", "cuda:0"
        def synthesize(self, request):
            calls["request"] = request.model_dump()
            return wav_bytes(), {"duration_s": 0.1}
        def unload(self):
            calls["unloaded"] = True
    monkeypatch.setattr(cli, "VoiceEngine", Engine)
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/" + name)
    def subprocess_run(command, **kwargs):
        calls["playback"] = (command, kwargs["input"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(cli.subprocess, "run", subprocess_run)
    assert cli.local_main(["[laughter] Olá!", "--instruct", "Female, low pitch", "--num-step", "8",
                           "--quantization", "int4", "--dtype", "float16", "--device", "cuda:0"]) == 0
    assert calls["startup"]["quantization"] == "int4"
    assert calls["request"]["instruct"] == "female, low pitch"
    assert calls["request"]["text"] == "[laughter] Olá!"
    assert calls["request"]["num_step"] == 8
    assert calls["playback"][0][-1] == "pipe:0"
    assert calls["playback"][1][:4] == b"RIFF"
    assert calls["unloaded"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("value", ["female, male", "happy", "[whisper]", ""])
def test_invalid_instruct_is_rejected(value):
    with pytest.raises(ValueError):
        validate_instruct(value)


@pytest.mark.parametrize("text", ["[whisper] Olá", "[laugh] Olá", "[laugth] Olá", "[cry] Olá"])
def test_unsupported_tags_are_rejected(text):
    with pytest.raises(ValueError):
        validate_text(text)


def test_valid_tags_and_phonemes_remain_unchanged():
    text = "[laughter] He plays the [B EY1 S] guitar. [sigh]"
    assert validate_text(text) == text


def test_online_reuses_api_without_loading_local_model(monkeypatch):
    real_client = httpx.Client
    requests = []
    def route(request):
        requests.append(request)
        if request.url.path == "/health":
            return httpx.Response(200, json={"model": "k2-fsa/OmniVoice", "quantization": "int8", "dtype": "auto", "loaded": True})
        return httpx.Response(200, content=wav_bytes(), headers={"content-type": "audio/wav"})
    monkeypatch.setattr(cli.httpx, "Client", lambda **kwargs: real_client(transport=httpx.MockTransport(route), **kwargs))
    monkeypatch.setattr(cli, "VoiceEngine", lambda **kwargs: pytest.fail("Online client loaded a local model"))
    assert cli.online_main(["[sigh] Olá!", "--instruct", "male, whisper", "--quantization", "int8", "--no-play"]) == 0
    import json
    payload = json.loads(requests[-1].content)
    assert payload["text"] == "[sigh] Olá!"
    assert payload["num_step"] == 16


def test_startup_mismatch_requires_restart():
    args = SimpleNamespace(quantization="int4", dtype=None, model=None, device=None)
    with pytest.raises(RuntimeError, match="--restart"):
        cli.match_config(args, {"quantization": "int8"})


def test_failed_synthesis_still_unloads(monkeypatch):
    calls = []
    class Engine:
        quantization, dtype, device = "none", "auto", "auto"
        def __init__(self, **kwargs): pass
        def synthesize(self, request): raise RuntimeError("out of memory")
        def unload(self): calls.append("unloaded")
    monkeypatch.setattr(cli, "VoiceEngine", Engine)
    assert cli.local_main(["Olá", "--no-play"]) == 1
    assert calls == ["unloaded"]


def test_service_default_and_startup_validation():
    assert SpeechRequest(text="Olá").num_step == 16
    with pytest.raises(ValueError): VoiceEngine(quantization="pretend-int2")
    with pytest.raises(ValueError): VoiceEngine(dtype="pretend-float8")


def test_complete_cached_installation_uses_offline_mode(monkeypatch, tmp_path):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    repository = tmp_path / "hub/models--k2-fsa--OmniVoice"
    (repository / "refs").mkdir(parents=True)
    (repository / "refs/main").write_text("revision")
    root = repository / "snapshots/revision"
    (root / "audio_tokenizer").mkdir(parents=True)
    for name in ["config.json", "model.safetensors", "tokenizer.json", "audio_tokenizer/model.safetensors"]:
        (root / name).write_bytes(b"test metadata")
    for name in ["activation", "rotary", "liger-kernels"]:
        (tmp_path / ("hub/kernels--kernels-community--" + name)).mkdir()
    cli.prefer_cached_hub("k2-fsa/OmniVoice")
    import os
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    cli.prefer_cached_hub("k2-fsa/OmniVoice")
    assert os.environ["HF_HUB_OFFLINE"] == "0"
