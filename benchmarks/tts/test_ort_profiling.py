"""Validate provider evidence processing without loading ORT or any model."""
import json
from types import SimpleNamespace
import pytest
from benchmarks.tts.adapters.ort_profiling import cuda_execution_proof


class Session:
    def __init__(self, path):
        self.path, self.stopped = path, 0
    def end_profiling(self):
        self.stopped += 1
        return str(self.path)


def test_hybrid_profile_requires_cuda_compute_and_is_only_finished_once(tmp_path):
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps([
        {'cat': 'Node', 'name': 'shape_kernel_time', 'dur': 2, 'args': {'provider': 'CPUExecutionProvider', 'op_name': 'Shape'}},
        {'cat': 'Node', 'name': 'conv_kernel_time', 'dur': 10, 'args': {'provider': 'CUDAExecutionProvider', 'op_name': 'Conv'}},
    ]))
    session = Session(path)
    adapter = SimpleNamespace(options={}, _cuda_proofs={})
    proof = cuda_execution_proof(adapter, session)
    assert proof['status'] == 'PASS'
    assert proof['cuda_compute_kernel_count'] == 1
    assert proof['providers']['CPUExecutionProvider']['op_counts'] == {'Shape': 1}
    assert cuda_execution_proof(adapter, session) == proof
    assert session.stopped == 1


def test_memcpy_without_cuda_compute_is_rejected_on_every_call(tmp_path):
    path = tmp_path / 'profile.json'
    path.write_text(json.dumps([
        {'cat': 'Node', 'name': 'copy_kernel_time', 'dur': 3, 'args': {'provider': 'CUDAExecutionProvider', 'op_name': 'MemcpyFromHost'}},
        {'cat': 'Node', 'name': 'conv_kernel_time', 'dur': 50, 'args': {'provider': 'CPUExecutionProvider', 'op_name': 'Conv'}},
    ]))
    session = Session(path)
    adapter = SimpleNamespace(options={}, _cuda_proofs={})
    for _ in range(2):
        with pytest.raises(RuntimeError, match='no CUDA compute kernels'):
            cuda_execution_proof(adapter, session)
    assert session.stopped == 1
