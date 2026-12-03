import io
import threading

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from jukebokx.api import create_app
from jukebokx.voice import SpeechRequest, VoiceEngine
from jukebokx.widget import VoiceLab


class FakeModel:
    sampling_rate = 24000

    def create_voice_clone_prompt(self, **kwargs):
        return {"ref_text": kwargs["ref_text"]}

    def generate(self, **kwargs):
        return [np.zeros(2400, dtype=np.float32)]


def test_http_wav_in_memory_and_lifecycle(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loads = []
    def loader():
        loads.append(1)
        return FakeModel()
    engine = VoiceEngine(loader=loader)
    with TestClient(create_app(engine, api_key="test")) as client:
        assert client.get("/health").status_code == 401
        client.headers["Authorization"] = "Bearer test"
        assert not client.get("/health").json()["loaded"]
        for _ in range(2):
            response = client.post("/v1/audio/speech", json={"text": "Olá!"})
            assert response.status_code == 200
            assert response.headers["content-type"] == "audio/wav"
            assert response.headers["cache-control"] == "no-store"
            audio, rate = sf.read(io.BytesIO(response.content))
            assert rate == 24000 and len(audio) == 2400
        assert len(loads) == 1
        assert client.post("/model/unload").json()["loaded"] is False
        assert client.post("/model/load").json()["loaded"] is True
        assert len(loads) == 2
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("payload", [{"text": " "}, {"text": "x" * 601},
    {"text": "Olá", "num_step": 100}, {"text": "Olá", "speed": 0},
    {"text": "Olá", "unknown": True}])
def test_invalid_requests_do_not_load_model(payload):
    def unexpected_load():
        raise AssertionError("Não deve carregar")
    engine = VoiceEngine(loader=unexpected_load)
    with TestClient(create_app(engine, api_key="")) as client:
        assert client.post("/v1/audio/speech", json=payload).status_code == 422
        assert not engine.status()["loaded"]


def test_busy_does_not_unload_model():
    entered, release = threading.Event(), threading.Event()
    class BlockingModel(FakeModel):
        def generate(self, **kwargs):
            entered.set()
            assert release.wait(timeout=5)
            return super().generate(**kwargs)
    engine = VoiceEngine(loader=BlockingModel)
    with TestClient(create_app(engine, api_key="")) as client:
        result = []
        thread = threading.Thread(target=lambda: result.append(client.post(
            "/v1/audio/speech", json={"text": "Olá"})))
        thread.start()
        try:
            assert entered.wait(timeout=5)
            assert client.post("/model/unload").status_code == 409
            assert client.post("/v1/audio/speech", json={"text": "Olá"}).status_code == 409
            assert engine.status()["loaded"]
        finally:
            release.set()
            thread.join(timeout=5)
        assert result[0].status_code == 200


def test_failed_generation_releases_lock_and_hides_input():
    class BrokenModel(FakeModel):
        def generate(self, **kwargs):
            raise RuntimeError(kwargs["text"])
    engine = VoiceEngine(loader=BrokenModel)
    with TestClient(create_app(engine, api_key="")) as client:
        response = client.post("/v1/audio/speech", json={"text": "privado"})
        assert response.status_code == 503
        assert "privado" not in response.text
        assert not engine.status()["busy"]
        assert client.post("/model/unload").status_code == 200


def test_player_clears_audio():
    lab = VoiceLab(engine=VoiceEngine(loader=FakeModel))
    lab.generate()
    assert lab.player.value[:4] == b"RIFF"
    lab.clear()
    assert lab.player.value == b""
    lab.unload()
    assert not lab.engine.status()["loaded"]


def test_notebook_server_and_remote_player_share_model():
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    local = VoiceLab(engine=VoiceEngine(loader=FakeModel), port=port)
    remote = VoiceLab(base_url=f"http://127.0.0.1:{port}")
    try:
        local.start_api()
        remote.generate()
        assert remote.player.value[:4] == b"RIFF"
        assert local.engine.status()["loaded"]
        remote.unload()
        assert not local.engine.status()["loaded"]
    finally:
        remote.clear()
        local.stop_api()
    assert not local.thread.is_alive()


def test_save_hook_strips_embedded_audio():
    from pathlib import Path
    from traitlets.config import Config
    config = Config()
    namespace = {"get_config": lambda: config}
    path = Path(__file__).resolve().parents[1] / ".jupyter/jupyter_server_config.py"
    exec(compile(path.read_text(), str(path), "exec"), namespace)
    model = {"type": "notebook", "content": {"metadata": {"widgets": {"state": "audio"}},
        "cells": [{"cell_type": "code", "outputs": ["audio"], "execution_count": 1}]}}
    config.FileContentsManager.pre_save_hook(model)
    assert model["content"]["metadata"] == {}
    assert model["content"]["cells"][0]["outputs"] == []


def test_managed_shutdown_is_optional_and_authenticated():
    calls = []
    engine = VoiceEngine(loader=FakeModel)
    with TestClient(create_app(engine, api_key="secret", shutdown_callback=lambda: calls.append("stop"))) as client:
        assert client.post("/server/shutdown").status_code == 401
        assert calls == []
        assert client.post("/server/shutdown", headers={"Authorization": "Bearer secret"}).json() == {"stopping": True}
        assert calls == ["stop"]
    with TestClient(create_app(engine, api_key="")) as client:
        assert client.post("/server/shutdown").status_code == 404


def test_reference_is_reused_per_voice_and_released_on_unload():
    class RecordingModel(FakeModel):
        def __init__(self):
            self.generated = []
            self.prompts = []
        def generate(self, **kwargs):
            self.generated.append(kwargs)
            assert "seed" not in kwargs and "stabilize_voice" not in kwargs
            return super().generate(**kwargs)
        def create_voice_clone_prompt(self, **kwargs):
            prompt = object()
            self.prompts.append(prompt)
            return prompt
    model = RecordingModel()
    engine = VoiceEngine(loader=lambda: model)
    _, first = engine.synthesize(SpeechRequest(text="Olá!", instruct="female, low pitch"))
    _, second = engine.synthesize(SpeechRequest(text="Outra frase.", instruct="female, low pitch"))
    assert len(model.prompts) == 1
    assert first["voice_mode"] == second["voice_mode"] == "generated_reference"
    assert second["reference_preparation_s"] == 0
    assert model.generated[-1]["voice_clone_prompt"] is model.prompts[0]
    assert engine.status()["cached_voice_references"] == 1
    engine.synthesize(SpeechRequest(text="Outra voz.", instruct="male"))
    assert len(model.prompts) == 2
    engine.unload()
    assert engine.status()["cached_voice_references"] == 0


def test_native_voice_design_can_be_requested_without_reference():
    class RecordingModel(FakeModel):
        def __init__(self): self.calls = []
        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return super().generate(**kwargs)
        def create_voice_clone_prompt(self, **kwargs):
            pytest.fail("Reference should not be built in raw Voice Design mode")
    model = RecordingModel()
    engine = VoiceEngine(loader=lambda: model)
    _, metrics = engine.synthesize(SpeechRequest(text="Olá!", stabilize_voice=False))
    assert len(model.calls) == 1
    assert "voice_clone_prompt" not in model.calls[0]
    assert metrics["voice_mode"] == "voice_design"
