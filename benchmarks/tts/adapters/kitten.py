"""Official KittenTTS 2 Tiny ONNX (Pico/Nano/Mini), neutral controls only."""
import json
import time
from .base import AudioResult, BaseAdapter, UnsupportedControl


class Adapter(BaseAdapter):
    def load(self):
        from kittenml import KittenTTS2Tiny
        config = json.loads((self.model_dir / 'config.json').read_text())
        if config.get('type') != 'KITTEN2_TINY':
            raise ValueError('This adapter supports Pico/Nano/Mini, not Ternary')
        self.family = config['family']
        self.voices = {'en': 'Otis', 'pt': 'Rafael' if self.family == 'mini' else 'Gustavo'}
        self.voices.update(self.options.get('voices', {}))
        if 'languages' in self.options:
            languages = set(self.options['languages'])
            if not languages or not languages.issubset(self.voices):
                raise ValueError('languages must select a nonempty subset of en/pt')
            self.voices = {language: voice for language, voice in self.voices.items() if language in languages}
        self.model = KittenTTS2Tiny(str(self.model_dir), backend='onnx', device='cuda' if self.device.startswith('cuda') else self.device,
                               weights=self.options.get('quantization', 'int4'), threads=self.threads)
        # Official wrapper is lazy: materialize models and voice packs in load(),
        # without inference, so model initialization is not charged to warm synthesis.
        if self.device.startswith('cuda'):
            import onnxruntime as ort
            ort.preload_dlls(directory='')
            for language in self.voices:
                entry = self.model.config['languages'][language]
                path = self.model._model_files(entry)[self.model.weights]
                if path in self.model._sessions:
                    continue
                settings = ort.SessionOptions()
                settings.intra_op_num_threads = self.threads
                settings.inter_op_num_threads = 1
                from .ort_profiling import configure_cuda_profiling
                configure_cuda_profiling(self, settings)
                session = ort.InferenceSession(self.model._fetch(path), sess_options=settings,
                    providers=[('CUDAExecutionProvider', {'device_id': int(self.device.split(':')[1]) if ':' in self.device else 0})])
                if session.get_providers()[0] != 'CUDAExecutionProvider':
                    raise RuntimeError('CUDA execution provider unavailable; refusing CPU fallback')
                self.model._sessions[path] = session
        for language, voice in self.voices.items():
            self.model._session(language)
            self.model._pack(language, voice.lower())
        self.model.frontend

    def synthesize(self, text, language, condition='neutral', **case):
        if case.get('emotion_sequence'):
            raise UnsupportedControl('No documented native within-utterance emotion sequence')
        language = {'pt-br': 'pt', 'pt-BR': 'pt', 'pt_BR': 'pt', 'en-US': 'en'}.get(language, language)
        if language not in self.voices or condition != 'neutral' or case.get('event'):
            raise UnsupportedControl('Tiny supports PT/EN neutral speech; no documented emotions or vocal events')
        import numpy as np
        started = time.perf_counter()
        chunks, first = [], None
        for chunk in self.model.generate_stream(text, voice=self.voices[language], language=language,
                                               speed=float(case.get('native_parameters', {}).get('speed', case.get('speed', 1.0)))):
            if first is None:
                first = time.perf_counter() - started
            chunks.append(np.asarray(chunk, dtype=np.float32))
        # Same native inter-sentence gap as official generate().
        gap = np.zeros(int(0.15 * self.model.sample_rate), dtype=np.float32)
        joined = []
        for chunk in chunks:
            if joined:
                joined.append(gap)
            joined.append(chunk)
        audio = np.concatenate(joined) if joined else np.zeros(0, dtype=np.float32)
        extra = {'voice': self.voices[language], 'streaming_unit': 'native phoneme chunk'}
        if self.device.startswith('cuda'):
            if self.model.runtime == 'onnx':
                from .ort_profiling import cuda_execution_proof
                extra['ort_execution_proof'] = cuda_execution_proof(self, self.model._session(language))
            else:
                extra['cuda_runtime_proof'] = self._torch_cuda_proof
        return AudioResult(audio, self.model.sample_rate, first_audio_s=first, extra=extra)

    def metadata(self):
        return {'execution_device': self.device, 'gpu_cpu_fallback': 'CUDA primary required; CPU graph nodes permitted and one-shot profiling verifies actual CUDA compute', 'hybrid_runtime': self.device.startswith('cuda'), 'runtime': 'kittenml ONNX Runtime', 'quantization': self.options.get('quantization', 'int4'),
                'voices': getattr(self, 'voices', {}), 'sample_rate': 24000,
                'native_control_tests': [{'id': 'speed-slow', 'native_parameters': {'speed': 0.8}}, {'id': 'speed-fast', 'native_parameters': {'speed': 1.2}}], 'native_pitch_control': 'UNSUPPORTED', 'emotion_sequence': 'UNSUPPORTED', 'conditions': ['neutral'], 'events': [], 'pt_br_regional_claim': 'not explicit in official docs'}
