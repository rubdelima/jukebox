"""Build the ARM C++ host serially with the inference lock and thermal guard."""
import fcntl
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import psutil

from benchmark_arm import ROOT, ProcessSampler, kill_child_group, stop_reason, temperatures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, choices=[1, 2], default=1)
    parser.add_argument('--max-temp', type=float, default=90)
    args = parser.parse_args()
    output = ROOT / 'benchmarks/tts/arm/build'
    output.mkdir(parents=True, exist_ok=True)
    records = []
    environment = dict(os.environ, JOBS=str(args.jobs), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    with (output.parent / '.inference.lock').open('w') as lock:
        print('Waiting for inference lock before native build', flush=True)
        fcntl.flock(lock, fcntl.LOCK_EX)
        start = time.monotonic()
        reason = None
        with (output / 'kitten-cpp.log').open('w') as log:
            child = subprocess.Popen(['bash', 'benchmarks/tts/scripts/build_kitten_cpp_arm.sh'],
                                     cwd=ROOT, env=environment, start_new_session=True,
                                     stdout=log, stderr=subprocess.STDOUT,
                                     preexec_fn=lambda: os.sched_setaffinity(0, {6, 7} if args.jobs == 2 else {6}))
            sampler = ProcessSampler(child.pid, psutil)
            try:
                while child.poll() is None:
                    thermal = temperatures()
                    sample = dict(elapsed_s=time.monotonic()-start,
                                  temperature_max_c=max(thermal.values()) if thermal else None,
                                  mem_available_bytes=psutil.virtual_memory().available,
                                  **sampler.sample())
                    records.append(sample)
                    reason = stop_reason(sample, sample['elapsed_s'], args.max_temp, 1800)
                    if reason:
                        kill_child_group(child)
                        break
                    time.sleep(1)
            finally:
                kill_child_group(child)
        result = dict(status='PASS' if not reason and child.returncode == 0 else 'FAIL',
                      reason=reason, returncode=child.returncode, samples=records,
                      inference_executed=False)
        (output / 'kitten-cpp.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps({key:value for key,value in result.items() if key != 'samples'}), flush=True)
        return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
