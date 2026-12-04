"""Sequential benchmark coordinator; each configuration has its own process."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
B = ROOT / 'benchmarks/tts'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True)
    parser.add_argument('--threads', nargs='+', type=int, default=[2, 4, 8])
    parser.add_argument('--phases', nargs='+', default=['smoke', 'timing', 'scenarios'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--timeout', type=int, default=14400, help='Seconds per isolated worker')
    args = parser.parse_args()
    for model in args.models:
        config_path = B / 'configs/models' / (model + '.json')
        config = json.loads(config_path.read_text())
        executable = config.get('python', str(ROOT / '.venv/bin/python'))
        for phase in args.phases:
            threads_list = args.threads if phase in {'timing', 'base'} else [4]
            for threads in threads_list:
                label = f'{model}_{args.device.replace(":", "-")}_t{threads}_{phase}'
                state_dir = B / 'metrics/worker_states'
                state_dir.mkdir(exist_ok=True)
                state_file = state_dir / f'{label}_{time.time_ns()}.json'
                cmd = [executable, str(B/'scripts/worker.py'), '--config', str(config_path), '--threads', str(threads), '--device', args.device, '--phase', phase, '--state-file', str(state_file)]
                env = dict(os.environ, PYTHONPATH=str(ROOT), HF_HUB_OFFLINE='1', USE_HUB_KERNELS='0')
                env.update(config.get('environment', {}))
                print(f'START {label}', flush=True)
                log_path = B / 'logs' / f'{label}_{time.time_ns()}.log'
                with log_path.open('w', encoding='utf-8') as log:
                    process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        deadline = None
                        while process.poll() is None:
                            if deadline is None and state_file.exists():
                                deadline = time.monotonic() + args.timeout
                            if deadline is not None and time.monotonic() > deadline:
                                raise subprocess.TimeoutExpired(cmd, args.timeout)
                            time.sleep(0.1)
                        code = process.returncode
                    except subprocess.TimeoutExpired:
                        import signal
                        os.killpg(process.pid, signal.SIGTERM)
                        process.wait(timeout=30)
                        code = 124
                state = json.loads(state_file.read_text()) if state_file.exists() else dict(model=model)
                state.update(completed_at=time.time(), exit_code=code)
                state_file.write_text(json.dumps(state), encoding='utf-8')
                print(f'END {label} exit={code}', flush=True)
                if code != 0:
                    with (B/'metrics/worker_failures.jsonl').open('a') as f:
                        f.write(json.dumps(dict(kind='worker', model=model, status='FAIL', phase=phase, device=args.device, threads=threads, exit_code=code, log=str(log_path.relative_to(B)), timestamp=time.time()))+'\n')
                    # Failed model initialization won't improve with more threads.
                    break
        subprocess.run([sys.executable, str(B/'scripts/collect.py')], check=True)


if __name__ == '__main__':
    main()
