"""Decode every preserved waveform, and check every evaluation media URL."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://127.0.0.1:8877')
    args = p.parse_args()
    results = []
    for path in sorted((ROOT/'audio').rglob('*.wav')):
        try:
            wave, rate = sf.read(path, dtype='float32')
            assert wave.ndim == 1 and wave.size and rate > 0 and np.isfinite(wave).all()
            results.append(dict(path=str(path.relative_to(ROOT)), status='PASS', frames=wave.size, sample_rate=rate, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        except Exception as e:
            results.append(dict(path=str(path.relative_to(ROOT)), status='FAIL', error=str(e)))
    manifest = json.loads((ROOT/'evaluation/manifest.json').read_text())
    failures = []
    for sample in manifest['samples']:
        try:
            with urllib.request.urlopen(args.url + '/media/' + sample['id'], timeout=10) as r:
                assert r.status == 200 and r.read(4) == b'RIFF'
        except Exception as e:
            failures.append(dict(id=sample['id'], error=str(e)))
    (ROOT/'metrics/audio_validation.json').write_text(json.dumps(dict(files=results, http_failures=failures, scope='decoding/transport only; no perceived-quality rating'), indent=2))
    print(json.dumps(dict(files=len(results), decode_failures=sum(r['status']=='FAIL' for r in results), http_samples=len(manifest['samples']), http_failures=len(failures))))
    return 1 if failures or any(r['status']=='FAIL' for r in results) else 0


if __name__ == '__main__':
    raise SystemExit(main())
