"""Consolidate append-only runs. This script never assigns listening scores."""
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    if not keys:
        keys = ['status']
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k,v in row.items()})


def main():
    rows = []
    for path in sorted((ROOT / 'metrics').glob('*.jsonl')):
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                row['source_log'] = path.name
                rows.append(row)
    write_csv(ROOT / 'metrics/runs.csv', rows)
    groups = {}
    samples = []
    for row in rows:
        if row.get('status') != 'PASS' or row.get('kind') != 'audio':
            continue
        key = tuple(row.get(k) for k in ['model', 'device', 'threads', 'phase', 'language', 'scenario_id', 'condition'])
        if not row.get('warmup'):
            groups.setdefault(key, []).append(row)
        if not row.get('warmup'):
            sample = dict(row)
            sample['id'] = hashlib.sha256(row['audio'].encode()).hexdigest()[:20]
            samples.append(sample)
    summaries = []
    for key, runs in groups.items():
        row = dict(zip(['model', 'device', 'threads', 'phase', 'language', 'scenario_id', 'condition'], key))
        row['n'] = len(runs)
        for metric in ['generation_s', 'synthesis_excluding_reference_s', 'rtf', 'audio_duration_s', 'first_audio_s', 'process_peak_rss_bytes', 'peak_vram_bytes', 'reference_preparation_s', 'load_s']:
            values = [r[metric] for r in runs if r.get(metric) is not None]
            if values:
                row.update({f'{metric}_median': statistics.median(values), f'{metric}_min': min(values), f'{metric}_max': max(values)})
        summaries.append(row)
    write_csv(ROOT / 'metrics/summary.csv', summaries)
    # Early smoke attempts predate UUID filenames. Never expose duplicate media IDs.
    unique = {}
    for sample in samples:
        old = unique.get(sample['id'])
        if old is None or sample.get('timestamp', '') >= old.get('timestamp', ''):
            unique[sample['id']] = sample
    samples = list(unique.values())
    coverage = {}
    fields = ['model','device','threads','phase','language','scenario_id','condition','text','status','error']
    for row in rows:
        if row.get('kind') == 'audio':
            key = tuple(row.get(k) for k in fields[:7])
            coverage[key] = {k:row.get(k) for k in fields}
    (ROOT / 'evaluation/manifest.json').write_text(json.dumps(dict(samples=samples, coverage=list(coverage.values()), scores_are_human_only=True), ensure_ascii=False, indent=2))
    scores = ROOT / 'evaluation/human_scores.csv'
    if not scores.exists():
        scores.write_text('sample_id,naturalness,emotion,portuguese,fluency,english,identity,laughter,pauses,whisper,emotion_shift,pronunciation,artifacts,preference,comments\n')
    print(json.dumps(dict(individual_rows=len(rows), samples=len(samples), summary_groups=len(summaries))))


if __name__ == '__main__':
    main()
