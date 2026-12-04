"""Official Multilingual V3 only; never substitute Turbo or legacy V2 controls."""
import hashlib
import time
import os
from pathlib import Path

from .base import AudioResult, BaseAdapter, UnsupportedControl


class Adapter(BaseAdapter):
    def load(self):
        # HF offline flags do not control pkuseg's separate GitHub downloader.
        # Fail before native tokenizer initialization rather than silently network
        # during a timed model load. Setup verifies/unpacks this official asset.
        pkuseg = Path(os.environ.get("PKUSEG_HOME", "~/.pkuseg")).expanduser()
        archive = pkuseg / "spacy_ontonotes.zip"
        if not archive.exists() or not all((pkuseg / "spacy_ontonotes" / f).is_file()
                                           for f in ("features.msgpack", "weights.npz")):
            raise RuntimeError("Run scripts/prepare_chatterbox_text_assets.py before timing; mandatory pkuseg cache absent")
        if hashlib.sha256(archive.read_bytes()).hexdigest() != "b216e7f92de7ae285aeab8feba2faa8ea8216e5995ff6fb3d391cc8356db1bfe":
            raise RuntimeError("pkuseg asset SHA256 mismatch")
        import torch
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS

        torch.set_num_threads(self.threads)
        if self.options.get("quantization", "none") != "none":
            raise UnsupportedControl("Official V3 adapter supports unquantized FP32 only")
        if self.options.get("dtype", "float32") not in {"auto", "float32"}:
            raise UnsupportedControl("Official V3 from_local loads FP32; another precision needs a separate adapter configuration")
        self.model = ChatterboxMultilingualTTS.from_local(
            self.model_dir, self.device, t3_model="v3"
        )
        from .parameter_counts import count_pipeline_parameters
        self._parameter_counts = count_pipeline_parameters({
            "t3": self.model.t3, "s3gen": self.model.s3gen, "voice_encoder": self.model.ve,
            "native_watermarker": getattr(self.model.watermarker, "perth_net", None),
        })
        self._reference_ready = False
        self._reference_hash = None

    def synthesize(self, text, language, condition="neutral", **case):
        import torch

        language = {"pt-br": "pt", "pt_BR": "pt"}.get(language, language)
        if language not in {"pt", "en"}:
            raise UnsupportedControl(f"Benchmark language {language!r} is unsupported")
        # Exaggeration is a continuous native expressiveness control, not a named
        # happy/sad/angry classifier. No invented emotion-to-number mappings.
        if condition != "neutral" or case.get("event") or case.get("emotion_sequence"):
            raise UnsupportedControl("Multilingual V3 has no documented named emotion/event tags")
        if float(case.get("speed", 1.0)) != 1.0:
            raise UnsupportedControl("Multilingual V3 generate has no documented speed control")
        if "[" in text or "]" in text:
            raise UnsupportedControl("Turbo paralinguistic tags are not documented for Multilingual V3")
        reference = self.options.get("reference_audio")
        if not reference or not self.options.get("reference_provenance"):
            raise UnsupportedControl(
                "Adult male comparison requires a fixed authorized reference_audio and reference_provenance; "
                "the bundled default voice has unspecified gender"
            )
        overrides = case.get("native_parameters", {})
        if set(overrides) - {"exaggeration", "cfg_weight", "temperature", "repetition_penalty", "min_p", "top_p"}:
            raise UnsupportedControl("Unknown Multilingual V3 native parameter")
        native = {key: overrides.get(key, case.get(key, self.options.get(key, default))) for key, default in {
            "exaggeration": .5, "cfg_weight": .5, "temperature": .8,
            "repetition_penalty": 1.2, "min_p": .05, "top_p": 1.0,
        }.items()}
        preparation = 0.0
        if not self._reference_ready:
            started = time.perf_counter()
            from pathlib import Path
            self._reference_hash = hashlib.sha256(Path(reference).read_bytes()).hexdigest()
            self.model.prepare_conditionals(reference, exaggeration=native["exaggeration"])
            preparation = time.perf_counter() - started
            self._reference_ready = True
        seed = int(case.get("seed", self.options.get("seed", 42)))
        with torch.random.fork_rng(), torch.inference_mode():
            torch.manual_seed(seed)
            audio = self.model.generate(text, language_id=language, **native)
        return AudioResult(audio.detach().cpu().numpy().reshape(-1), self.model.sr,
                           reference_preparation_s=preparation,
                           extra={"native_controls": native, "seed": seed,
                                  "reference_sha256": self._reference_hash,
                                  "reference_provenance": self.options["reference_provenance"],
                                  "native_watermark": True})

    def metadata(self):
        counts = getattr(self, "_parameter_counts", None)
        return {"model": "Chatterbox Multilingual V3",
                "parameters": counts["total_parameters"] if counts else None,
                "parameter_count_kind": "loaded Torch pipeline unique registered parameters, including T3, S3Gen, voice encoder and native Perth watermark network; excludes buffers and non-Torch text frontend",
                "parameter_counts": counts,
                "source_family_size_label_parameters": 500_000_000,
                "source_family_size_label_note": "Official500M family label; separate from measured complete-pipeline parameter count",
                "checkpoint": "t3_mtl23ls_v3.safetensors",
                "text_asset": {"name": "spacy_ontonotes.zip", "bytes": 34567143,
                               "sha256": "b216e7f92de7ae285aeab8feba2faa8ea8216e5995ff6fb3d391cc8356db1bfe",
                               "offline_preflight": True},
                "runtime": "pytorch", "precision": "fp32", "streaming": False,
                "languages": ["pt", "en"], "pt_br_specific": False,
                "conditions": ["neutral"], "events": [],
                "native_control_tests": [
                    {"id": "exaggeration-low", "native_parameters": {"exaggeration": .25}},
                    {"id": "exaggeration-default", "native_parameters": {"exaggeration": .5}},
                    {"id": "exaggeration-high", "native_parameters": {"exaggeration": .75}},
                    {"id": "temperature-low", "native_parameters": {"temperature": .6}},
                    {"id": "temperature-default", "native_parameters": {"temperature": .8}},
                    {"id": "temperature-high", "native_parameters": {"temperature": 1.0}}],
                "male_identity": "requires authorized fixed adult male reference",
                "source_commit": "ab55923c27757c90cfcc407baa57dc25a7d25217",
                "weight_revision": "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"}

    def close(self):
        self.model = None
