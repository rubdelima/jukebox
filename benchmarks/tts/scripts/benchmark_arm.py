"""Supervise one resident CPU worker, preserving completed rows/audio on abort.

This module does nothing until main() is invoked. Requires psutil in the Python
used for the supervisor; the worker uses its own configuration's Python.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]


def resolve_path(value, root=ROOT):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def executable_path(value, root=ROOT):
    path = Path(value).expanduser()
    return os.path.abspath(path if path.is_absolute() else root / path)


def read_state(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def temperatures(thermal_root=Path('/sys/class/thermal')):
    values = {}
    for zone in thermal_root.glob('thermal_zone*'):
        try:
            value = float((zone / 'temp').read_text().strip())
            if abs(value) > 1000:
                value /= 1000
            if -40 <= value <= 200:
                label = (zone / 'type').read_text().strip() if (zone / 'type').exists() else zone.name
                values[f'{zone.name}:{label}'] = value
        except (OSError, ValueError):
            pass
    return values


def measured_stage(state):
    try:
        return state.get('stage') == 'synthesizing' and int(state.get('repeat', -1)) >= 0
    except (ValueError, TypeError):
        return False


def stop_reason(sample, elapsed, max_temp, timeout, min_available=64 * 1024 * 1024):
    if sample.get('temperature_max_c') is not None and sample['temperature_max_c'] >= max_temp:
        return 'TEMPERATURE_LIMIT'
    if sample.get('mem_available_bytes') is not None and sample['mem_available_bytes'] < min_available:
        return 'MEMORY_AVAILABLE_LIMIT'
    if elapsed >= timeout:
        return 'TIMEOUT'
    return None


def distribution(values):
    values = [value for value in values if value is not None]
    if not values:
        return {'n': 0, 'min': None, 'median': None, 'max': None}
    return {'n': len(values), 'min': min(values), 'median': statistics.median(values), 'max': max(values)}


def summarize_worker_rows(rows):
    measured = [row for row in rows if row.get('kind') == 'audio' and row.get('status') == 'PASS'
                and row.get('language') == 'pt-br' and row.get('scenario_id') == 'BASE'
                and not row.get('warmup') and row.get('repeat', -1) >= 0]
    keys = ['generation_s', 'synthesis_excluding_reference_s', 'audio_duration_s', 'rtf', 'first_audio_s']
    return {'measured_repeats': sorted(row['repeat'] for row in measured),
            'per_inference': [{key:row.get(key) for key in ['repeat', 'audio', *keys]} for row in measured],
            'statistics': {key:distribution([row.get(key) for row in measured]) for key in keys},
            'load_records': [row for row in rows if row.get('kind') == 'load'],
            'load_excluded_from_inference_statistics': True,
            'warmup_rows_excluded': sum(row.get('kind') == 'audio' and bool(row.get('warmup')) for row in rows)}


class ProcessSampler:
    def __init__(self, pid, psutil_module):
        self.psutil = psutil_module
        self.root = psutil_module.Process(pid)
        self.processes = {}

    def sample(self):
        psutil = self.psutil
        try:
            current = [self.root, *self.root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            current = []
        rss = swap = 0
        cpu = 0.0
        pids = []
        for candidate in current:
            process = self.processes.setdefault(candidate.pid, candidate)
            try:
                rss += process.memory_info().rss
                try:
                    swap += getattr(process.memory_full_info(), 'swap', 0)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
                cpu += process.cpu_percent(interval=None)
                pids.append(process.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return {'process_tree_rss_bytes': rss, 'process_tree_swap_bytes': swap,
                'process_tree_cpu_percent': cpu, 'process_tree_pids': pids}


def hardware_context(psutil, cpus):
    try:
        cpuinfo = Path('/proc/cpuinfo').read_text()
    except OSError:
        cpuinfo = ''
    return {'platform': platform.platform(), 'architecture': platform.machine(),
            'hostname': platform.node(), 'python': platform.python_version(),
            'cpu_count_logical': psutil.cpu_count(), 'cpu_count_physical': psutil.cpu_count(logical=False),
            'cpu_pinning': cpus, 'inherited_by_descendants': True,
            'supervisor_affinity': sorted(os.sched_getaffinity(0)),
            'system_memory_total_bytes': psutil.virtual_memory().total,
            'system_swap_total_bytes': psutil.swap_memory().total, 'proc_cpuinfo': cpuinfo}


def kill_child_group(child):
    """Only this newly created process session/group; never pkill/global cleanup."""
    if child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--cpus', default='6,7')
    parser.add_argument('--max-temp', type=float, default=80)
    parser.add_argument('--timeout', type=float, default=2400)
    parser.add_argument('--output-root', default='benchmarks/tts/arm')
    args = parser.parse_args()
    import psutil

    if args.timeout <= 0 or args.threads < 1:
        parser.error('timeout and threads must be positive')
    cpus = sorted(set(int(cpu) for cpu in args.cpus.split(',')))
    if not cpus or not set(cpus) <= os.sched_getaffinity(0):
        parser.error('Requested CPUs are outside the current allowed CPU affinity')
    # Allow the board to cool between separate models; never include this idle
    # interval in model loading or inference timings.
    cooling_started = time.monotonic()
    while True:
        thermal = temperatures()
        if not thermal or max(thermal.values()) <= 55:
            break
        if time.monotonic() - cooling_started >= 120:
            print('COOLDOWN_TIMEOUT: board did not return below 55 C; no worker started', flush=True)
            return 1
        time.sleep(2)
    config_path = resolve_path(args.config)
    config = json.loads(config_path.read_text())
    # Resolving the executable's symlink escapes the virtual environment and
    # makes Python lose its installed dependencies (uv links to a shared binary).
    config['python'] = executable_path(config.get('python', '.venv/bin/python'))
    config['model_dir'] = str(resolve_path(config['model_dir']))
    ident = config['id']
    if Path(ident).name != ident or ident in {'.', '..'}:
        parser.error('Configuration id must be a single filename component')
    output = resolve_path(args.output_root)
    for directory in ['metrics', 'audio', 'state', 'logs', 'configs', 'summary']:
        (output / directory).mkdir(parents=True, exist_ok=True)
    label = f"{ident}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}_{os.getpid()}"
    normalized = output / 'configs' / (label + '.json')
    normalized.write_text(json.dumps(config, indent=2) + '\n')
    state_file = output / 'state' / (ident + '.json')
    state_file.unlink(missing_ok=True)
    sample_path = output / 'metrics' / (label + '_monitor.csv')
    log_path = output / 'logs' / (label + '.log')
    summary_path = output / 'summary' / (label + '.json')
    existing = set((output / 'metrics').glob('*.jsonl'))
    command = [config['python'], str(ROOT/'benchmarks/tts/scripts/worker.py'), '--config', str(normalized),
               '--phase', 'base', '--languages', 'pt-br', '--threads', str(args.threads), '--device', 'cpu',
               '--repeats', '3', '--state-file', str(state_file), '--output-root', str(output)]
    environment = dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE='1', USE_HUB_KERNELS='0',
                       OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                       OPENBLAS_NUM_THREADS=str(args.threads), TOKENIZERS_PARALLELISM='false')
    environment.update(config.get('environment', {}))
    context = hardware_context(psutil, cpus)
    samples = []
    child = None
    reason = None
    error = None
    started = time.monotonic()
    acquired_start = None
    print(f'START {ident} CPUs={cpus} threads={args.threads}; monitor={sample_path}', flush=True)
    try:
        with log_path.open('w') as log, sample_path.open('w', newline='') as stream:
            child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, preexec_fn=lambda: os.sched_setaffinity(0, cpus))
            sampler = ProcessSampler(child.pid, psutil)
            writer = None
            while True:
                elapsed = time.monotonic() - started
                state = read_state(state_file)
                if state and acquired_start is None:
                    acquired_start = time.monotonic()
                thermal = temperatures()
                sample = dict(timestamp_utc=datetime.now(timezone.utc).isoformat(), elapsed_s=elapsed,
                              stage=state.get('stage'), repeat=state.get('repeat'),
                              measured_synthesis=measured_stage(state),
                              temperature_max_c=max(thermal.values()) if thermal else None,
                              thermal_zones_c=json.dumps(thermal),
                              mem_available_bytes=psutil.virtual_memory().available,
                              system_swap_used_bytes=psutil.swap_memory().used,
                              system_cpu_percent=psutil.cpu_percent(interval=None), **sampler.sample())
                # psutil may return one entry per cpufreq policy on ARM,
                # rather than one per core. Read each core's sysfs link directly.
                frequencies = {}
                for cpu in cpus:
                    try:
                        frequencies[cpu] = int(Path(f'/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq').read_text()) / 1000
                    except (OSError, ValueError):
                        pass
                sample['pinned_cpu_frequency_mhz'] = json.dumps(frequencies)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(sample))
                    writer.writeheader()
                writer.writerow({**sample, 'process_tree_pids': json.dumps(sample['process_tree_pids'])})
                stream.flush()
                samples.append(sample)
                active_elapsed = time.monotonic() - acquired_start if acquired_start is not None else 0
                reason = stop_reason(sample, active_elapsed, args.max_temp, args.timeout)
                if acquired_start is None and elapsed >= 3600:
                    reason = 'QUEUE_TIMEOUT'
                if reason:
                    kill_child_group(child)
                    break
                if child.poll() is not None:
                    break
                time.sleep(0.2)
            child.wait(timeout=10)
    except KeyboardInterrupt:
        reason = 'INTERRUPTED'
        if child is not None:
            kill_child_group(child)
    except Exception as exc:
        reason = 'SUPERVISOR_ERROR'
        error = f'{type(exc).__name__}: {exc}'
        if child is not None:
            kill_child_group(child)
    paths = sorted(set((output/'metrics').glob('*.jsonl')) - existing)
    rows = []
    for path in paths:
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                if row.get('model') == ident:
                    rows.append(row)
            except ValueError:
                pass  # Completed rows remain usable if final append was interrupted.
    result = summarize_worker_rows(rows)
    if reason is None and (child is None or child.returncode != 0):
        reason = 'WORKER_EXIT_FAILURE'
    if reason is None and (result['measured_repeats'] != [0, 1, 2] or any(row.get('status') == 'FAIL' for row in rows)):
        reason = 'INCOMPLETE_OR_FAILED_MEASUREMENTS'
    measured_samples = [sample for sample in samples if sample['measured_synthesis']]
    summary = dict(model=ident, status='FAIL' if reason else 'PASS', reason=reason, error=error,
                   worker_returncode=child.returncode if child else None, command=command,
                   elapsed_including_load_and_warmup_s=time.monotonic()-started,
                   queue_wait_s=(acquired_start-started) if acquired_start is not None else None,
                   limits={'max_temperature_c':args.max_temp, 'min_mem_available_bytes':64*1024*1024, 'timeout_s':args.timeout},
                   hardware=context, worker_rows=[str(path) for path in paths], monitor_csv=str(sample_path),
                   log=str(log_path), sample_interval_s=0.2,
                   overall_peak_rss_bytes=max((s['process_tree_rss_bytes'] for s in samples), default=None),
                   overall_peak_swap_bytes=max((s['process_tree_swap_bytes'] for s in samples), default=None),
                   measured_synthesis_peak_rss_bytes=max((s['process_tree_rss_bytes'] for s in measured_samples), default=None),
                   measured_synthesis_peak_swap_bytes=max((s['process_tree_swap_bytes'] for s in measured_samples), default=None),
                   maximum_temperature_c=max((s['temperature_max_c'] for s in samples if s['temperature_max_c'] is not None), default=None),
                   cpu_frequency_note='Sampled current frequency, not a claim of sustained clock or NPU acceleration', **result)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status':summary['status'], 'reason':reason, 'summary':str(summary_path)}, ensure_ascii=False), flush=True)
    return 1 if reason else 0


if __name__ == '__main__':
    raise SystemExit(main())
