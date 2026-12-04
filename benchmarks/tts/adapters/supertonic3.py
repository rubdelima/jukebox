"""Official Supertonic 3 SDK, fixed M1 voice; no synthetic emotion mappings."""
from .base import AudioResult, BaseAdapter, UnsupportedControl


class Adapter(BaseAdapter):
    def load(self):
        if self.device != "cpu":
            raise UnsupportedControl("supertonic 1.3.1 SDK uses CPUExecutionProvider only")
        from supertonic import TTS

        self.model = TTS(model="supertonic-3", model_dir=self.model_dir,
                         auto_download=False, intra_op_num_threads=self.threads,
                         inter_op_num_threads=1)
        self.voice = self.model.get_voice_style("M1")

    def synthesize(self, text, language, condition="neutral", **case):
        import numpy as np

        lang = {"pt-BR": "pt", "pt-br": "pt", "en-US": "en"}.get(language, language)
        if lang not in ("pt", "en"):
            raise UnsupportedControl(f"Benchmark language unavailable: {language}")
        if condition != "neutral":
            raise UnsupportedControl(f"No documented native emotion control: {condition}")
        event = case.get("event")
        tags = {"laughter": "<laugh>", "laugh": "<laugh>", "sigh": "<sigh>", "breath": "<breath>"}
        if event and event not in tags:
            raise UnsupportedControl(f"No documented expression tag: {event}")
        rendered = text
        if event:
            if case.get("event_position") == "after_first_sentence":
                import re
                match = re.search(r"[.!?](?=\s|$)", text)
                index = match.end() if match else len(text)
                rendered = text[:index] + " " + tags[event] + text[index:]
            else:
                rendered = tags[event] + (" " if text else "") + text
        native = dict(case.get("native_parameters") or case.get("native") or {})
        if "speed" in case:
            native["speed"] = case["speed"]
        allowed = {"total_steps", "speed", "max_chunk_length", "silence_duration"}
        if native.keys() - allowed:
            raise UnsupportedControl(f"Unknown native parameters: {sorted(native.keys()-allowed)}")
        wav, _ = self.model.synthesize(rendered, voice_style=self.voice, lang=lang, **native)
        return AudioResult(np.asarray(wav, dtype=np.float32).reshape(-1), self.model.sample_rate,
                           extra={"voice": "M1", "rendered_text": rendered, "native_parameters": native})

    def metadata(self):
        return {"model": "supertone-oss-archive/supertonic-3", "runtime": "supertonic==1.3.1 / ONNX Runtime",
                "precision": "float32", "parameter_count": None, "published_parameter_count_approx": 99000000,
                "voices": {"pt": "M1", "en": "M1"}, "languages": ["pt", "en"],
                "conditions": ["neutral"], "events": ["laughter", "sigh", "breath"],
                "native_control_tests": [
                    {"id": "steps-4", "native_parameters": {"total_steps": 4}},
                    {"id": "steps-8", "native_parameters": {"total_steps": 8}},
                    {"id": "steps-16", "native_parameters": {"total_steps": 16}},
                    {"id": "chunk-pause-015", "native_parameters": {"silence_duration": 0.15},
                     "applicability": "S10 or another multi-chunk input; no effect for one chunk"},
                    {"id": "chunk-pause-030", "native_parameters": {"silence_duration": 0.3},
                     "applicability": "S10 or another multi-chunk input; no effect for one chunk"},
                    {"id": "chunk-pause-060", "native_parameters": {"silence_duration": 0.6},
                     "applicability": "S10 or another multi-chunk input; no effect for one chunk"}],
                "streaming": False, "brazilian_portuguese_documented": False,
                "limits": ["No documented emotional instructions", "M1 gender naming is male; age not explicitly documented",
                           "SDK applies its native text normalization and chunking"]}

    def close(self):
        self.model = self.voice = None
