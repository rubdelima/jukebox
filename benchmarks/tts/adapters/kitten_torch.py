"""Official KittenTTS2 Tiny FP32 PyTorch GPU route, distinct from CPU INT4 ONNX.

CUDA ORT DequantizeLinear does not support these official INT4 graphs. The
upstream repository ships float32 .safetensors for its own PyTorch backend;
no converted/generated/fake FP16 or FP32 ONNX export is introduced here.
"""
import json
from .kitten import Adapter as OnnxAdapter


class Adapter(OnnxAdapter):
    def load(self):
        import torch
        from kittenml import KittenTTS2Tiny
        if self.options.get('backend') != 'torch':
            raise ValueError("Explicit options.backend='torch' required")
        if not self.device.startswith('cuda'):
            raise ValueError('This configuration is the explicit CUDA FP32 benchmark variant')
        if self.options.get('quantization', 'fp32') != 'fp32':
            raise ValueError('Official Tiny torch backend uses float32 weights')
        torch.set_num_threads(self.threads)
        config = json.loads((self.model_dir / 'config.json').read_text())
        if config.get('type') != 'KITTEN2_TINY':
            raise ValueError('Expected official Tiny Pico/Nano/Mini model directory')
        self.family = config['family']
        self.voices = {'en': 'Otis', 'pt': 'Rafael' if self.family == 'mini' else 'Gustavo'}
        self.voices.update(self.options.get('voices', {}))
        self.model = KittenTTS2Tiny(str(self.model_dir), backend='torch', device=self.device,
                                   weights='fp32', threads=self.threads)
        placements = {}
        for language, voice in self.voices.items():
            model = self.model._torch_model(language)
            devices = sorted({str(p.device) for p in model.net.parameters()})
            dtypes = sorted({str(p.dtype) for p in model.net.parameters()})
            if not devices or any(not device.startswith('cuda') for device in devices):
                raise RuntimeError('Tiny torch weights did not load entirely on CUDA')
            if dtypes != ['torch.float32']:
                raise RuntimeError(f'Expected FP32 parameters, got {dtypes}')
            placements[language] = {'parameter_devices': devices, 'parameter_dtypes': dtypes,
                                    'parameters': model.n_params}
            self.model._pack(language, voice.lower())
        self.model.frontend
        self._torch_cuda_proof = {'runtime': 'official torch backend', 'model_placement': placements,
            'note': 'Placement verified at load; upstream TorchModel creates inputs on same CUDA device and returns .cpu().numpy() after forward. No ONNX profiling applies.'}

    def metadata(self):
        result = super().metadata()
        result.update(runtime='official kittenml PyTorch FP32 backend', backend='torch',
                      quantization='none (official float32 .safetensors)', weights='fp32',
                      runtime_precision='float32, no autocast/fp16 conversion',
                      gpu_cpu_fallback='no model fallback: all neural parameters required on CUDA; text frontend remains CPU',
                      hybrid_runtime='CPU text frontend + CUDA PyTorch synthesis',
                      cuda_model_placement=getattr(self, '_torch_cuda_proof', {}),
                      precision_comparison_note='CPU uses official INT4 ONNX; CUDA uses official FP32 PyTorch. Different precision/runtime must be disclosed in speed comparisons.',
                      sample_rate=24000, streaming_unit='native generate_stream phoneme chunks')
        return result
