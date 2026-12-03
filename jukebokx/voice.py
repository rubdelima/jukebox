"""OmniVoice carregado sob demanda. Nenhum áudio é escrito em disco."""
import gc
import io
import os
import threading
import time

import numpy as np
import soundfile as sf
from pydantic import BaseModel, ConfigDict, Field


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=600)
    language: str = Field(default="pt", min_length=2, max_length=40)
    instruct: str | None = Field(default=None, max_length=300)
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    num_step: int = Field(default=32, ge=4, le=64)
    duration: float | None = Field(default=None, gt=0, le=60)
    guidance_scale: float = Field(default=2.0, ge=0, le=10)
    t_shift: float = Field(default=0.1, gt=0, le=1)
    denoise: bool = True
    postprocess_output: bool = True
    layer_penalty_factor: float = Field(default=5.0, ge=0, le=100)
    position_temperature: float = Field(default=5.0, ge=0, le=100)
    class_temperature: float = Field(default=0.0, ge=0, le=10)


class BusyError(RuntimeError):
    pass


class VoiceEngine:
    def __init__(self, model_id=None, device=None, loader=None, quantization=None, dtype=None):
        self.model_id = model_id or os.getenv("JUKEBOKX_MODEL", "k2-fsa/OmniVoice")
        self.device = device or os.getenv("JUKEBOKX_DEVICE", "auto")
        self.quantization = quantization or os.getenv("JUKEBOKX_QUANTIZATION", "none")
        self.dtype = dtype or os.getenv("JUKEBOKX_DTYPE", "auto")
        if self.quantization not in {"none", "int8", "int4"}:
            raise ValueError("quantization must be none, int8 or int4")
        if self.dtype not in {"auto", "float16", "bfloat16", "float32"}:
            raise ValueError("dtype must be auto, float16, bfloat16 or float32")
        self.resolved_dtype = None
        self.quantized_linear_layers = 0
        self._model = None
        self._loader = loader
        self._lock = threading.Lock()

    def status(self):
        return {"model": self.model_id, "device": self.device,
                "quantization": self.quantization, "dtype": self.dtype,
                "resolved_dtype": self.resolved_dtype,
                "quantized_linear_layers": self.quantized_linear_layers,
                "loaded": self._model is not None, "busy": self._lock.locked()}

    def _load(self):
        if self._model is not None:
            return
        if self._loader:
            self._model = self._loader()
            return
        import torch
        from omnivoice import OmniVoice

        device = self.device
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Check PyTorch and the NVIDIA driver.")
        dtype_name = self.dtype
        if dtype_name == "auto":
            dtype_name = "float16" if device.startswith("cuda") else "float32"
        dtype = getattr(torch, dtype_name)
        kwargs = {}
        if self.quantization != "none":
            if not device.startswith("cuda"):
                raise ValueError("This int8/int4 backend requires NVIDIA CUDA. Use --quantization none on CPU.")
            import importlib.util
            if importlib.util.find_spec("bitsandbytes") is None:
                raise RuntimeError("bitsandbytes is missing. Run uv sync --group inference.")
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_8bit=self.quantization == "int8",
                load_in_4bit=self.quantization == "int4",
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        self._model = OmniVoice.from_pretrained(
            self.model_id, device_map=device,
            dtype=dtype, load_asr=False, **kwargs,
        ).eval()
        if self.quantization != "none":
            from bitsandbytes.nn import Linear4bit, Linear8bitLt
            layer_type = Linear4bit if self.quantization == "int4" else Linear8bitLt
            self.quantized_linear_layers = sum(isinstance(module, layer_type) for module in self._model.modules())
            if not self.quantized_linear_layers:
                self._model = None
                raise RuntimeError("Requested quantization was not applied: no quantized Linear layers found.")
        self.device = device
        self.resolved_dtype = dtype_name

    def load(self):
        if not self._lock.acquire(blocking=False):
            raise BusyError("Model busy; wait for the current operation.")
        try:
            self._load()
            return self.status() | {"busy": False}
        finally:
            self._lock.release()

    def unload(self):
        if not self._lock.acquire(blocking=False):
            raise BusyError("Model busy; wait for the current operation.")
        try:
            self._model = None
            self.quantized_linear_layers = 0
            gc.collect()
            # Não importa torch apenas para consultar/liberar um modelo ainda não usado.
            import sys
            torch = sys.modules.get("torch")
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return self.status() | {"busy": False}
        finally:
            self._lock.release()

    def synthesize(self, request: SpeechRequest):
        if not self._lock.acquire(blocking=False):
            raise BusyError("Model busy; wait for the current operation.")
        started = time.perf_counter()
        try:
            self._load()
            # OmniVoice.generate já usa no_grad; inference_mode reduz overhead adicional.
            import contextlib
            import sys
            torch = sys.modules.get("torch")
            context = torch.inference_mode() if torch is not None else contextlib.nullcontext()
            with context:
                audio = self._model.generate(**request.model_dump())[0]
            if hasattr(audio, "detach"):
                audio = audio.detach().float().cpu().numpy()
            audio = np.asarray(audio, dtype=np.float32).squeeze()
            if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
                raise RuntimeError("Model returned invalid audio.")
            rate = int(self._model.sampling_rate)
            with io.BytesIO() as buffer:
                sf.write(buffer, audio, rate, format="WAV", subtype="PCM_16")
                wav = buffer.getvalue()
            duration = len(audio) / rate
            elapsed = time.perf_counter() - started
            return wav, {"sample_rate": rate, "duration_s": duration,
                         "elapsed_s": elapsed, "rtf": elapsed / duration}
        finally:
            self._lock.release()
