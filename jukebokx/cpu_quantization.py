"""CPU-only INT8 transformer conversion; the waveform codec is deliberately untouched."""
import platform
import warnings


def _contiguous_embedding_indices(module, inputs):
    # OmniVoice indexes input_ids[:, 0, :], a strided view for batch size > 1.
    # quantized.embedding_byte requires contiguous indices, unlike float Embedding.
    return (inputs[0].contiguous(), *inputs[1:])


def quantize_transformer(module, backend=None):
    import torch
    from torch.ao.quantization import (
        quantize_dynamic, default_dynamic_qconfig, float_qparams_weight_only_qconfig,
    )
    from torch.ao.nn.quantized.dynamic import Linear
    from torch.ao.nn.quantized import Embedding

    supported = torch.backends.quantized.supported_engines
    if backend is None:
        # On the tested A733, oneDNN's batched transformer GEMM was substantially
        # faster than QNNPACK. Retain QNNPACK for builds without oneDNN support.
        preferred = ["onednn", "qnnpack"] if platform.machine() == "aarch64" else ["x86", "fbgemm", "qnnpack"]
        backend = next((name for name in preferred if name in supported), None)
    if backend is None or backend not in supported or backend == "none":
        raise RuntimeError("No supported CPU INT8 quantization engine is available in this PyTorch build.")
    torch.backends.quantized.engine = backend
    with warnings.catch_warnings():
        # The API is supported by our pinned PyTorch 2.8; its later removal does not
        # affect this pinned runtime. Do not suppress inference/runtime errors.
        warnings.filterwarnings("ignore", category=DeprecationWarning, message=r"torch\.ao\.quantization is deprecated.*")
        module = quantize_dynamic(module, {
            torch.nn.Linear: default_dynamic_qconfig,
            torch.nn.Embedding: float_qparams_weight_only_qconfig,
        }, inplace=True)
    for layer in module.modules():
        if isinstance(layer, Embedding):
            layer.register_forward_pre_hook(_contiguous_embedding_indices)
    linears = sum(isinstance(layer, Linear) for layer in module.modules())
    embeddings = sum(isinstance(layer, Embedding) for layer in module.modules())
    if not linears:
        raise RuntimeError("CPU INT8 conversion did not replace any Linear layers.")
    return module, backend, linears, embeddings
