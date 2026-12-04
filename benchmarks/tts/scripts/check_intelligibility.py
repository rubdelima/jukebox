"""Optional local ASR diagnostic; never rates naturalness, identity or emotion.

Run only after all synthesis benchmarks finish. Uses a separately installed
faster-whisper environment and a pre-existing local Whisper checkpoint.
"""
import argparse
import csv
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def words(text):
    return re.findall(r"\w+(?:'\w+)?", text.lower())


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, token in enumerate(reference, 1):
        current = [i]
        for j, other in enumerate(hypothesis, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(token != other)))
        previous = current
    return previous[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    from faster_whisper import WhisperModel
    model = WhisperModel(args.model_dir, device=args.device, compute_type='float16' if args.device == 'cuda' else 'int8', local_files_only=True)
    manifest = json.loads((ROOT/'evaluation/manifest.json').read_text())
    chosen = {}
    for sample in manifest['samples']:
        if sample['scenario_id'] != 'BASE' or sample['condition'] != 'neutral' or sample.get('repeat') != 0:
            continue
        key = (sample['model'], sample['language'])
        rank = (100 if sample['phase'] == 'timing' else 0) + (20 if sample['threads'] == 4 else 0) + (10 if sample['device'] == 'cpu' else 0)
        if key not in chosen or rank > chosen[key][0]:
            chosen[key] = (rank, sample)
    rows = []
    for _, sample in chosen.values():
        segments, _ = model.transcribe(str(ROOT/sample['audio']), language='pt' if sample['language'] == 'pt-br' else 'en', beam_size=1, condition_on_previous_text=False)
        transcription = ' '.join(segment.text.strip() for segment in segments)
        ref, hyp = words(sample['text']), words(transcription)
        row = dict(model=sample['model'], language=sample['language'], sample_id=sample['id'], audio=sample['audio'], reference_text=sample['text'], asr_transcript=transcription, word_edit_distance=edit_distance(ref,hyp), reference_word_count=len(ref), diagnostic_wer=edit_distance(ref,hyp)/len(ref), scope='single sample; ASR can err; not a perceived-quality/emotion rating')
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    with (ROOT/'metrics/asr_diagnostic.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['model'])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
