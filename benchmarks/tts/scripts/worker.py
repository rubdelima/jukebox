"""One model/configuration per process. Run through its isolated Python."""
import argparse
import csv
import fcntl
import importlib
import json
import os
from pathlib import Path
import platform
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
BENCH = ROOT / 'benchmarks/tts'
from benchmarks.tts.adapters.base import UnsupportedControl
from benchmarks.tts.configs.corpus import cases


class MemoryMonitor:
    def __init__(self):
        import psutil
        self.process = psutil.Process()
        self.peak = 0
        self.vram_peak = None
        self.nvml = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nvml = pynvml
            self.gpu = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:
            pass
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        import psutil
        while not self.stop.is_set():
            try:
                processes = [self.process] + self.process.children(recursive=True)
                rss = sum(p.memory_info().rss for p in processes if p.is_running())
                self.peak = max(self.peak, rss)
                if self.nvml is not None:
                    try:
                        ids = {p.pid for p in processes}
                        records = self.nvml.nvmlDeviceGetComputeRunningProcesses(self.gpu)
                        used = sum(p.usedGpuMemory for p in records if p.pid in ids and p.usedGpuMemory < 2**60)
                        self.vram_peak = max(self.vram_peak or 0, used)
                    except Exception:
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
            self.stop.wait(0.05)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()


def main():
    global BENCH
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', default='cpu')
    p.add_argument('--phase', choices=['smoke', 'timing', 'scenarios', 'base'], default='timing')
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--state-file', help='Coordinator handshake after acquiring the inference lock')
    p.add_argument('--languages', nargs='+', help='Restrict benchmark languages, e.g. pt-br')
    p.add_argument('--output-root', help='Separate artifact root, e.g. benchmarks/tts/arm')
    args = p.parse_args()
    if args.output_root:
        BENCH = Path(args.output_root).resolve()
        for directory in ['metrics', 'audio']:
            (BENCH/directory).mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), OPENBLAS_NUM_THREADS=str(args.threads), TOKENIZERS_PARALLELISM='false')
    config = json.loads(Path(args.config).read_text())

    def state(**fields):
        if not args.state_file:
            return
        path = Path(args.state_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(pid=os.getpid(), model=config['id'], device=args.device, threads=args.threads, acquired_at=time.time(), **fields)), encoding='utf-8')
        temporary.replace(path)
    # Advisory lock also protects independent invocations from overlapping inference.
    with (BENCH / '.inference.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state(stage='runtime_import')
        import numpy as np
        import soundfile as sf
        try:
            if not any(name in config['adapter'] for name in ('pocket', 'omnivoice', 'chatterbox', 'ternary')):
                raise ImportError('Not a Torch inference backend')
            import torch
            torch.set_num_threads(args.threads)
            if args.device.startswith('cuda'):
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            torch = None
        adapter_cls = getattr(importlib.import_module(config['adapter']), 'Adapter')
        adapter = adapter_cls(config.get('model_dir', ''), device=args.device, threads=args.threads, **config.get('options', {}))
        run_id = f"{config['id']}_{args.device.replace(':','-')}_t{args.threads}_{args.phase}_{uuid.uuid4().hex[:8]}"
        output = BENCH / 'metrics' / f'{run_id}.jsonl'
        common = dict(model=config['id'], device=args.device, threads=args.threads, phase=args.phase, architecture=platform.machine(), hostname=platform.node(), cpu_affinity=sorted(os.sched_getaffinity(0)), timestamp=time.strftime('%Y-%m-%dT%H:%M:%S%z'), config=config)

        def append(row):
            with output.open('a', encoding='utf-8') as f:
                f.write(json.dumps({**common, **row}, ensure_ascii=False, default=str) + '\n')
            print(json.dumps({k: v for k, v in row.items() if k in ['scenario_id', 'language', 'repeat', 'status', 'generation_s', 'error']}, ensure_ascii=True), flush=True)

        with MemoryMonitor() as memory:
            state(stage='loading', source_log=str(output))
            started = time.perf_counter()
            try:
                adapter.load()
                load_s = time.perf_counter() - started
                meta = adapter.metadata()
                append(dict(kind='load', status='PASS', load_s=load_s, process_peak_rss_bytes=memory.peak, metadata=meta))
                state(stage='loaded', load_s=load_s, source_log=str(output))
            except Exception as e:
                append(dict(kind='load', status='FAIL', load_s=time.perf_counter()-started, error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc()))
                try:
                    adapter.close()
                except Exception:
                    pass
                return 1
            selected = list(cases(full=args.phase == 'scenarios'))
            if args.phase == 'scenarios':
                selected = [c for c in selected if not c.get('repeat')]
            if args.phase in {'smoke', 'base'}:
                selected = [c for c in selected if c['scenario_id'] == 'BASE']
            if args.languages:
                selected = [c for c in selected if c['language'] in args.languages]
            if args.phase == 'scenarios':
                from benchmarks.tts.configs.corpus import BASE
                for control in meta.get('native_control_tests', []):
                    for language, text in BASE.items():
                        selected.append(dict(language=language, text=text, scenario_id='CTRL-' + control['id'], emotion_id='E00', condition='neutral', **{k:v for k,v in control.items() if k != 'id'}))
            first_synthesis = True
            for case in selected:
                repetitions = list(range(-int(config.get('warmups', config.get('warmup', 1))), args.repeats)) if case.get('repeat') and args.phase in {'timing', 'base'} else [0]
                for rep in repetitions:
                    payload = {k:v for k,v in case.items() if k != 'repeat'}
                    state(stage='synthesizing', repeat=rep, language=case['language'], scenario_id=case['scenario_id'], source_log=str(output))
                    started = time.perf_counter()
                    try:
                        result = adapter.synthesize(**payload)
                        if torch is not None and args.device.startswith('cuda'):
                            torch.cuda.synchronize()
                        elapsed = time.perf_counter() - started
                        wave = np.asarray(result.audio).squeeze()
                        if wave.ndim != 1 or not wave.size or not np.isfinite(wave).all() or np.max(np.abs(wave)) == 0:
                            raise ValueError('Empty, nonfinite, silent, or nonmono waveform')
                        duration = len(wave) / result.sample_rate
                        name = f"{config['id']}_{case['language']}_{case['scenario_id']}_{case['emotion_id']}_{args.device.replace(':','-')}-t{args.threads}-{args.phase}-r{rep}-{run_id.rsplit('_',1)[-1]}.wav"
                        dest = BENCH / 'audio' / config['id'] / case['language'] / name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        # Floating-point WAV preserves the original samples; no gain, trimming or filtering.
                        sf.write(dest, wave, result.sample_rate, subtype='FLOAT')
                        append(dict(kind='audio', status='PASS', **payload, repeat=rep, warmup=rep < 0, generation_s=elapsed, synthesis_excluding_reference_s=max(0, elapsed-result.reference_preparation_s), reference_preparation_s=result.reference_preparation_s, audio_duration_s=duration, rtf=elapsed/duration, first_audio_s=result.first_audio_s, first_audio_kind='native_chunk' if result.first_audio_s is not None else 'not_measured_nonstreaming', load_s=load_s, cold_start_s=load_s+elapsed if first_synthesis else None, process_peak_rss_bytes=memory.peak, peak_vram_bytes=memory.vram_peak if args.device.startswith('cuda') else None, torch_peak_allocated_bytes=torch.cuda.max_memory_allocated() if torch is not None and args.device.startswith('cuda') else None, sample_rate=result.sample_rate, audio=str(dest.relative_to(BENCH)), metadata=meta, extra=result.extra))
                        first_synthesis = False
                        state(stage='ready', repeat=rep, source_log=str(output))
                    except UnsupportedControl as e:
                        append(dict(kind='audio', status='UNSUPPORTED', **payload, repeat=rep, error=str(e)))
                        break
                    except Exception as e:
                        append(dict(kind='audio', status='FAIL', **payload, repeat=rep, generation_s=time.perf_counter()-started, error=f'{type(e).__name__}: {e}', traceback=traceback.format_exc()))
                        break
            adapter.close()
            state(stage='complete', source_log=str(output))
        print(f'RESULTS={output}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
