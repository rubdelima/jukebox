"""One-shot execution-provider evidence for hybrid CUDA/CPU ONNX graphs."""
import json
import os
from pathlib import Path
import uuid


def configure_cuda_profiling(adapter, settings):
    # Shape/host and unsupported graph nodes may legitimately remain on CPU.
    # Record the actual provider partition instead of banning all CPU nodes.
    if not hasattr(adapter, '_cuda_proofs'):
        adapter._cuda_proofs = {}
    if adapter.options.get('profile_cuda', True):
        folder = Path(__file__).resolve().parents[1] / 'metrics/ort_profiles'
        folder.mkdir(parents=True, exist_ok=True)
        settings.enable_profiling = True
        settings.profile_file_prefix = str(folder / f'{os.getpid()}_{uuid.uuid4().hex}')


def cuda_execution_proof(adapter, session):
    """Stop profiling after the first completed synthesis; retain proof thereafter.

    This is called only for CUDA adapters. First synthesis includes profiling and
    profile-validation overhead; subsequent warm runs have profiling disabled.
    """
    key = id(session)
    if key in adapter._cuda_proofs:
        result = adapter._cuda_proofs[key]
        if result['status'] == 'FAIL':
            raise RuntimeError(f"ORT profile contains no CUDA compute kernels: {result['profile']}")
        return result
    if not adapter.options.get('profile_cuda', True):
        return {'status': 'NOT_MEASURED', 'hybrid_runtime': True,
                'note': 'CUDA primary provider checked; actual kernel allocation not profiled'}
    profile = session.end_profiling()
    events = json.loads(Path(profile).read_text())
    providers = {}
    host_only = {'Shape', 'Size', 'Constant', 'Identity', 'Reshape', 'Squeeze', 'Unsqueeze'}
    cuda_compute = 0
    for event in events:
        args = event.get('args', {})
        provider = args.get('provider')
        if event.get('cat') != 'Node' or not provider or not event.get('name', '').endswith('_kernel_time'):
            continue
        op = args.get('op_name', 'unknown')
        data = providers.setdefault(provider, {'kernel_count': 0, 'kernel_time_us': 0.0, 'op_counts': {}})
        data['kernel_count'] += 1
        data['kernel_time_us'] += float(event.get('dur', 0))
        data['op_counts'][op] = data['op_counts'].get(op, 0) + 1
        if provider == 'CUDAExecutionProvider' and not op.startswith('Memcpy') and op not in host_only:
            cuda_compute += 1
    result = {'status': 'PASS' if cuda_compute else 'FAIL', 'profile': str(Path(profile).resolve()),
              'hybrid_runtime': True, 'providers': providers, 'cuda_compute_kernel_count': cuda_compute,
              'note': 'CPU EP graph nodes permitted and disclosed. Counts/times cover the first synthesis only; first synthesis includes profiling/validation overhead. CUDA kernels are asynchronous provider events, not a wall-clock speed estimate.'}
    adapter._cuda_proofs[key] = result
    if not cuda_compute:
        raise RuntimeError(f'ORT profile contains no CUDA compute kernels; refusing GPU result: {profile}')
    return result
