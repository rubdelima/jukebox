import pytest


@pytest.mark.parametrize("backend", ["qnnpack", "onednn"])
def test_cpu_int8_replaces_linear_and_embedding_and_keeps_inference_working(backend):
    torch = pytest.importorskip("torch")
    from jukebokx.cpu_quantization import quantize_transformer
    if backend not in torch.backends.quantized.supported_engines:
        pytest.skip(f"This PyTorch build lacks {backend}")
    class SmallTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(32, 16)
            self.projection = torch.nn.Linear(16, 16)
        def forward(self, ids):
            return self.projection(self.embedding(ids))
    previous_backend = torch.backends.quantized.engine
    try:
        torch.manual_seed(42)
        model = SmallTransformer().eval()
        ids = (torch.arange(48).reshape(2, 8, 3) % 32)[:, 0, :]
        assert not ids.is_contiguous()
        expected = model(ids)
        quantized, selected_backend, linears, embeddings = quantize_transformer(model, backend=backend)
        actual = quantized(ids)
        assert selected_backend == backend and linears == 1 and embeddings == 1
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()
        assert torch.allclose(actual, expected, atol=0.08, rtol=0.1)
    finally:
        torch.backends.quantized.engine = previous_backend
