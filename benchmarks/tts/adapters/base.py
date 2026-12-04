from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class UnsupportedControl(ValueError):
    """A requested language/condition/control is not documented for this model."""


@dataclass
class AudioResult:
    # A one-dimensional numpy float waveform, with no external effects/normalization.
    audio: Any
    sample_rate: int
    first_audio_s: float | None = None
    reference_preparation_s: float = 0.0
    extra: dict = field(default_factory=dict)


class BaseAdapter:
    """Importable as module:Adapter, under an isolated model environment.

    init must not load weights. load() handles loading so the harness can time it.
    synthesize() may raise UnsupportedControl. 'neutral' must be supported for each
    eligible language. Native controls only: never infer fake emotion settings.
    case carries scenario_id/emotion_id and optional native control overrides.
    """
    def __init__(self, model_dir: str, device: str = "cpu", threads: int = 2, **options):
        self.model_dir = Path(model_dir)
        self.device = device
        self.threads = threads
        self.options = options

    def load(self):
        raise NotImplementedError

    def synthesize(self, text: str, language: str, condition: str = "neutral", **case) -> AudioResult:
        raise NotImplementedError

    def metadata(self) -> dict:
        """Return voice IDs, runtime, precision, parameter count (or None) and limits."""
        return {}

    def close(self):
        pass
