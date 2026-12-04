"""One existing Portuguese sample per requested model, for an initial listen."""
import json
import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = [
    ('Supertonic 3', ['supertonic3']),
    ('Pocket TTS', ['pocket']),
    ('Kitten TTS 2 Pico', ['kitten-2-pico']),
    ('Kitten TTS 2 Nano', ['kitten-2-nano']),
    ('Kitten TTS 2 Mini', ['kitten-2-mini']),
    ('Kitten TTS 2 Ternary', ['kitten-2-ternary-cpp', 'kitten-2-ternary']),
    ('Kokoro 82M', ['kokoro']),
    ('Chatterbox Multilingual V3', ['chatterbox-v3']),
    ('OmniVoice', ['omnivoice-cuda', 'omnivoice']),
    ('Piper', ['piper']),
]


def main():
    samples = json.loads((ROOT/'evaluation/manifest.json').read_text())['samples']
    capabilities = {r['id']: r for r in csv.DictReader((ROOT/'metrics/capabilities.csv').open())}
    selection = []
    for label, ids in FAMILIES:
        candidates = [s for s in samples if s['model'] in ids and s['language'] == 'pt-br' and s['scenario_id'] == 'BASE' and s['condition'] == 'neutral' and s.get('repeat') == 0]
        if not candidates:
            raise RuntimeError(f'No existing sample for {label}')
        def rank(s):
            return (len(ids)-ids.index(s['model']), s['threads'] == 4, s['device'] == 'cpu', s['phase'] == 'timing', s.get('timestamp', ''))
        sample = max(candidates, key=rank)
        assert (ROOT/sample['audio']).is_file()
        process_rows = [json.loads(line) for line in (ROOT/'metrics'/sample['source_log']).read_text(encoding='utf-8').splitlines() if line.strip()]
        measured = [r for r in process_rows if r.get('kind') == 'audio' and r.get('status') == 'PASS' and r.get('scenario_id') == 'BASE' and r.get('language') == 'pt-br' and r.get('condition') == 'neutral' and not r.get('warmup')]
        cap = capabilities.get('omnivoice' if sample['model'] == 'omnivoice-cuda' else sample['model'], {})
        weight_value = cap.get('weights_selected_total_bytes') or cap.get('weights_primary_bytes') or '0'
        weights = json.loads(weight_value)
        weights = sum(weights.values()) if isinstance(weights, dict) else weights
        metrics = dict(generation_s=statistics.median(r['generation_s'] for r in measured), measurements=len(measured), warm=sample['phase']=='timing', process_peak_rss_bytes=max(r.get('process_peak_rss_bytes') or r.get('peak_rss_bytes') or 0 for r in process_rows), peak_vram_bytes=max(r.get('peak_vram_bytes') or 0 for r in process_rows), weights_bytes=weights, weights_scope='selected assets where available, otherwise main neural graph; excludes Python/environment and caches', memory_scope='maximum observed over entire source process, including model load and all requests', device=sample['device'])
        selection.append(dict(label=label, id=sample['id'], text=sample['text'], duration_s=sample['audio_duration_s'], model=sample['model'], audio=sample['audio'], device=sample['device'], threads=sample['threads'], source_log=sample['source_log'], metrics=metrics))
    data = dict(samples=selection, total_duration_s=sum(s['duration_s'] for s in selection), scope='Initial voice preference only. One original Portuguese sample per model. No automated quality ranking.')
    (ROOT/'evaluation/shortlist.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'{len(selection)} samples; {data["total_duration_s"]:.1f} seconds in total; no new inference.')


if __name__ == '__main__':
    main()
