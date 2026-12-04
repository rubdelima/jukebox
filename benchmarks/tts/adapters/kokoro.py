"""Kokoro82M via explicitly identified community ONNX conversion."""
from .base import AudioResult, BaseAdapter, UnsupportedControl


class Adapter(BaseAdapter):
    def load(self):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        self.providers = ['CPUExecutionProvider']
        if self.device.startswith('cuda'):
            ort.preload_dlls(directory='')
            self.providers = [('CUDAExecutionProvider', {'device_id': int(self.device.split(':')[1]) if ':' in self.device else 0})]
        elif self.device != 'cpu':
            raise ValueError('Expected cpu or cuda device')
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = self.threads
        settings.inter_op_num_threads = 1
        if self.device.startswith('cuda'):
            from .ort_profiling import configure_cuda_profiling
            configure_cuda_profiling(self, settings)
        session = ort.InferenceSession(str(self.model_dir / 'kokoro-v1.0.int8.onnx'),
            sess_options=settings, providers=self.providers)
        if self.device.startswith('cuda') and session.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError('CUDA execution provider unavailable; refusing CPU fallback')
        self._ort_session = session
        self.model = Kokoro.from_session(session, str(self.model_dir / 'voices-v1.0.bin'))
        self.voices = {'en': 'am_michael', 'pt': 'pm_alex'}
        self.voices.update(self.options.get('voices', {}))

    def synthesize(self, text, language, condition='neutral', **case):
        if case.get('emotion_sequence'):
            raise UnsupportedControl('No documented native within-utterance emotion sequence')
        language = {'pt-br': 'pt', 'pt-BR': 'pt', 'pt_BR': 'pt', 'en-US': 'en'}.get(language, language)
        if language not in self.voices or condition != 'neutral' or case.get('event'):
            raise UnsupportedControl('Kokoro has no documented native emotion/event mechanism')
        audio, rate = self.model.create(text, voice=self.voices[language],
                                        lang={'en': 'en-us', 'pt': 'pt-br'}[language],
                                        speed=float(case.get('native_parameters', {}).get('speed', case.get('speed', 1.0))), trim=False)
        extra = {'voice': self.voices[language], 'first_audio_note': 'whole utterance; adapter does not claim native streaming'}
        if self.device.startswith('cuda'):
            from .ort_profiling import cuda_execution_proof
            extra['ort_execution_proof'] = cuda_execution_proof(self, self._ort_session)
        return AudioResult(audio, rate, extra=extra)

    def metadata(self):
        return {'execution_device': self.device, 'gpu_cpu_fallback': 'CUDA primary required; CPU graph nodes permitted and one-shot profiling verifies actual CUDA compute', 'hybrid_runtime': self.device.startswith('cuda'), 'runtime': 'kokoro-onnx==0.6.1 (community conversion)', 'parameters': 82000000,
                'quantization': 'upstream kokoro-v1.0.int8.onnx export',
                'voices': getattr(self, 'voices', {}), 'native_control_tests': [{'id': 'speed-slow', 'native_parameters': {'speed': 0.8}}, {'id': 'speed-fast', 'native_parameters': {'speed': 1.2}}], 'native_pitch_control': 'UNSUPPORTED', 'emotion_sequence': 'UNSUPPORTED', 'conditions': ['neutral'], 'events': []}
