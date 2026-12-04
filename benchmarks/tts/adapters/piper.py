"""Official Piper ONNX CPU; one fixed single-speaker voice per language."""
import json
import time
from .base import AudioResult, BaseAdapter, UnsupportedControl


class Adapter(BaseAdapter):
    def load(self):
        import onnxruntime as ort
        from piper_tts import PiperVoice
        from piper_tts.config import PiperConfig
        self.providers = ['CPUExecutionProvider']
        if self.device.startswith('cuda'):
            ort.preload_dlls(directory='')
            self.providers = [('CUDAExecutionProvider', {'device_id': int(self.device.split(':')[1]) if ':' in self.device else 0})]
        elif self.device != 'cpu':
            raise ValueError('Expected cpu or cuda device')
        self.voices = {'en': 'en_US-ryan-medium', 'pt': 'pt_BR-jeff-medium'}
        self.voices.update(self.options.get('voices', {}))
        self.models = {}
        for language, name in self.voices.items():
            path = self.model_dir / (name + '.onnx')
            config = PiperConfig.from_dict(json.loads(path.with_suffix('.onnx.json').read_text()))
            settings = ort.SessionOptions()
            settings.intra_op_num_threads = self.threads
            settings.inter_op_num_threads = 1
            # PiperVoice is an official dataclass; constructing it permits explicit
            # thread settings without temporarily replacing ORT globals.
            if self.device.startswith('cuda'):
                from .ort_profiling import configure_cuda_profiling
                configure_cuda_profiling(self, settings)
            session = ort.InferenceSession(str(path), sess_options=settings, providers=self.providers)
            if self.device.startswith('cuda') and session.get_providers()[0] != 'CUDAExecutionProvider':
                raise RuntimeError('CUDA execution provider unavailable; refusing CPU fallback')
            self.models[language] = PiperVoice(session=session, config=config)

    def synthesize(self, text, language, condition='neutral', **case):
        import numpy as np
        from piper_tts import SynthesisConfig
        if case.get('emotion_sequence'):
            raise UnsupportedControl('No documented native within-utterance emotion sequence')
        language = {'pt-br': 'pt', 'pt-BR': 'pt', 'pt_BR': 'pt', 'en-US': 'en'}.get(language, language)
        if language not in self.models or condition != 'neutral' or case.get('event'):
            raise UnsupportedControl('Piper has no documented native emotion/event mechanism')
        params = case.get('native_parameters', {})
        if set(params) - {'length_scale', 'noise_scale', 'noise_w_scale'}:
            raise UnsupportedControl('Unknown Piper native parameter')
        config = SynthesisConfig(normalize_audio=False, **params)
        if 'speed' in case:
            config.length_scale = 1.0 / float(case['speed'])
        started, chunks, first = time.perf_counter(), [], None
        for chunk in self.models[language].synthesize(text, syn_config=config):
            if first is None:
                first = time.perf_counter() - started
            chunks.append(chunk.audio_float_array)
        extra = {'voice': self.voices[language], 'streaming_unit': 'native sentence'}
        if self.device.startswith('cuda'):
            from .ort_profiling import cuda_execution_proof
            extra['ort_execution_proof'] = cuda_execution_proof(self, self.models[language].session)
        return AudioResult(np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32),
                           self.models[language].config.sample_rate, first_audio_s=first, extra=extra)

    def metadata(self):
        return {'execution_device': self.device, 'gpu_cpu_fallback': 'CUDA primary required; CPU graph nodes permitted and one-shot profiling verifies actual CUDA compute', 'hybrid_runtime': self.device.startswith('cuda'), 'runtime': 'piper-tts==1.9.0 / ONNX Runtime', 'quantization': 'official medium ONNX float weights',
                'voices': getattr(self, 'voices', {}), 'native_control_tests': [{'id': 'length-slow', 'native_parameters': {'length_scale': 1.2}}, {'id': 'length-fast', 'native_parameters': {'length_scale': 0.8}}, {'id': 'noise-low', 'native_parameters': {'noise_scale': 0.3}}, {'id': 'noise-high', 'native_parameters': {'noise_scale': 0.8}}, {'id': 'noise-w-low', 'native_parameters': {'noise_w_scale': 0.1}}, {'id': 'noise-w-high', 'native_parameters': {'noise_w_scale': 0.6}}], 'native_pitch_control': 'UNSUPPORTED', 'emotion_sequence': 'UNSUPPORTED', 'conditions': ['neutral'], 'events': [],
                'speaker_age_gender_verification': 'listen before accepting demographic match'}
