"""Pocket TTS 4.0.1, offline language bundles and official male voice states.

The preparation script writes configs with local paths. No HF request is needed
at inference. options.languages can load a single language for separate load/RAM
measurements; default loads both. Portuguese 24-layer is a separate variant.
"""
import time

from .base import AudioResult, BaseAdapter, UnsupportedControl


class Adapter(BaseAdapter):
    def load(self):
        import torch
        from pocket_tts import TTSModel

        torch.set_num_threads(self.threads)
        self.models, self.voices, self.reference_times = {}, {}, {}
        self.language_variants = {"pt": self.options.get("portuguese_variant", "portuguese"),
                                  "en": "english"}
        if self.language_variants["pt"] not in ("portuguese", "portuguese_24l"):
            raise UnsupportedControl("Choose portuguese or portuguese_24l")
        quantize = self.options.get("quantization", "none")
        if quantize not in ("none", "int8"):
            raise UnsupportedControl("Pocket supports none or native dynamic int8")
        if quantize == "int8" and self.device != "cpu":
            raise UnsupportedControl("Pocket dynamic int8 requires CPU")
        allowed = {"temp", "sampler_decode_steps", "noise_clamp", "eos_threshold"}
        params = dict(self.options.get("native_parameters", {}))
        if params.keys() - allowed:
            raise UnsupportedControl(f"Unknown model parameters: {sorted(params.keys()-allowed)}")
        for lang in self.options.get("languages", ["pt", "en"]):
            variant = self.language_variants[lang]
            model = TTSModel.load_model(config=self.model_dir / (variant + ".yaml"),
                                        quantize=quantize == "int8", **params)
            model.to(self.device)
            voice_id = "rafael" if lang == "pt" else "charles"
            started = time.perf_counter()
            voice = model.get_state_for_audio_prompt(self.model_dir / variant / (voice_id + ".safetensors"))
            self.reference_times[lang] = time.perf_counter() - started
            self.models[lang], self.voices[lang] = model, voice

    def synthesize(self, text, language, condition="neutral", **case):
        import numpy as np

        lang = {"pt-BR": "pt", "pt-br": "pt", "en-US": "en"}.get(language, language)
        if lang not in self.models:
            raise UnsupportedControl(f"Language not loaded: {language}")
        if condition != "neutral" or case.get("event"):
            raise UnsupportedControl("Pocket has no documented native emotion/event control")
        if case.get("speed", 1.0) != 1.0:
            raise UnsupportedControl("Pocket has no documented native speaking-speed control")
        params = dict(case.get("native_parameters") or case.get("native") or {})
        allowed = {"max_tokens", "frames_after_eos", "teacher_force_previous_chunk"}
        if params.keys() - allowed:
            raise UnsupportedControl(f"Unknown synthesis parameters: {sorted(params.keys()-allowed)}")
        model = self.models[lang]
        chunks, first = [], None
        started = time.perf_counter()
        for chunk in model.generate_audio_stream(self.voices[lang], text, copy_state=True, **params):
            # .cpu synchronizes a GPU chunk before reporting its availability.
            audio = chunk.detach().cpu().numpy().reshape(-1)
            if audio.size:
                if first is None:
                    first = time.perf_counter() - started
                chunks.append(audio)
        waveform = np.concatenate(chunks).astype(np.float32) if chunks else np.empty(0, dtype=np.float32)
        return AudioResult(waveform, model.sample_rate, first_audio_s=first,
                           reference_preparation_s=0.0,
                           extra={"voice": "rafael" if lang == "pt" else "charles",
                                  "variant": self.language_variants[lang], "rendered_text": text,
                                  "native_parameters": params})

    def metadata(self):
        from .parameter_counts import count_pipeline_parameters

        models = getattr(self, "models", {})
        accounting = {lang: count_pipeline_parameters({"model": model}) for lang, model in models.items()}
        counts = {lang: values["total_parameters"] for lang, values in accounting.items()}
        floating = {lang: values["floating_parameters"] for lang, values in accounting.items()}
        return {"model": "kyutai/pocket-tts-without-voice-cloning", "runtime": "pocket-tts==4.0.1 / PyTorch",
                "precision": "float32" if self.options.get("quantization", "none") == "none" else "dynamic_int8",
                "checkpoint_storage_precision": "bfloat16", "parameter_count": sum(counts.values()) or None,
                "parameter_count_by_language": counts,
                "floating_parameter_count_by_language": floating,
                "parameter_accounting_by_language": accounting,
                "parameter_count_note": "Includes registered parameters and packed quantized weights/biases; excludes runtime state and voice caches. Earlier int8 smoke metadata counted only registered parameters and underreported total size.",
                "reference_preparation_during_load_s": getattr(self, "reference_times", {}), "voices": {"pt": "rafael", "en": "charles"},
                "conditions": ["neutral"], "events": [], "streaming": True,
                "native_control_tests": [],
                "startup_control_tests": [
                    {"id": "temp-04", "config": "pocket-temp-04.json", "native_parameters": {"temp": 0.4}},
                    {"id": "temp-07", "config": "pocket-temp-07.json", "native_parameters": {"temp": 0.7}},
                    {"id": "temp-10", "config": "pocket-temp-10.json", "native_parameters": {"temp": 1.0}},
                    {"id": "dynamic-int8", "config": "pocket-int8.json", "quantization": "int8"}],
                "brazilian_portuguese_documented": True,
                "limits": ["Separate model per language; default load includes both",
                           "Native text formatting may capitalize/add punctuation",
                           "GPU is documented as experimental; dynamic int8 CPU only",
                           "Voice gender/age must be confirmed by listening; not encoded in catalog metadata"]}

    def close(self):
        self.models, self.voices = {}, {}
