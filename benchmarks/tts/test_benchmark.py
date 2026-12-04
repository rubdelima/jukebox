"""Protocol regression checks; no installed models, inference or network needed."""
import csv
import json
from pathlib import Path

import pytest

from benchmarks.tts.configs.corpus import BASE, SCENARIOS, cases
from benchmarks.tts.adapters.base import UnsupportedControl


def test_base_texts_are_verbatim_twenty_words_and_roundtrip():
    expected = {
        'pt-br': 'Hoje o dia está bonito, podemos preparar um café, colocar uma música tranquila e conversar sobre os nossos planos futuros.',
        'en': 'Today is a beautiful day, we can make some coffee, play relaxing music, and talk about our plans for tomorrow.',
    }
    assert BASE == expected
    assert all(len(text.split()) == 20 for text in BASE.values())
    restored = json.loads(json.dumps(list(cases()), ensure_ascii=False))
    for language, text in expected.items():
        base_cases = [case for case in restored if case['language'] == language and case['scenario_id'] == 'BASE']
        assert len(base_cases) == 12
        assert all(case['text'] == text for case in base_cases)


def test_required_scenarios_and_event_positions_preserve_source_text():
    rows = list(cases())
    for language, index in [('pt-br', 0), ('en', 1)]:
        for scenario in SCENARIOS:
            matching = [r for r in rows if r['language'] == language and r['scenario_id'] == scenario]
            assert len(matching) == 1
            assert matching[0]['text'] == SCENARIOS[scenario][index]
        laugh = next(r for r in rows if r['language'] == language and r['scenario_id'] == 'S03')
        assert laugh['event'] == 'laughter'
        assert laugh['event_position'] == 'after_first_sentence'
        assert len([r for r in rows if r['language'] == language and r['scenario_id'].startswith('S11-')]) == 10
    assert len([r for r in rows if r['scenario_id'] == 'S12']) == 1


def test_collector_excludes_warmups_and_keeps_variants_separate(tmp_path, monkeypatch):
    from benchmarks.tts.scripts import collect
    (tmp_path / 'metrics').mkdir()
    (tmp_path / 'evaluation').mkdir()
    rows = []
    for model, times in [('kitten-2-pico', [100, 1, 2, 3]), ('kitten-2-nano', [200, 4, 5, 6])]:
        for rep, elapsed in zip([-1, 0, 1, 2], times):
            rows.append(dict(kind='audio', status='PASS', model=model, device='cpu', threads=4,
                             phase='timing', language='pt-br', scenario_id='BASE', condition='neutral',
                             repeat=rep, warmup=rep == -1, generation_s=elapsed, rtf=elapsed / 10,
                             audio=f'audio/{model}/r{rep}.wav'))
    (tmp_path / 'metrics/run.jsonl').write_text('\n'.join(json.dumps(row) for row in rows))
    monkeypatch.setattr(collect, 'ROOT', tmp_path)
    collect.main()
    summaries = list(csv.DictReader((tmp_path / 'metrics/summary.csv').open()))
    assert {r['model']: (int(r['n']), float(r['generation_s_median'])) for r in summaries} == {
        'kitten-2-pico': (3, 2.0), 'kitten-2-nano': (3, 5.0)}
    manifest = json.loads((tmp_path / 'evaluation/manifest.json').read_text())
    assert len(manifest['samples']) == 6
    assert {s['repeat'] for s in manifest['samples']} == {0, 1, 2}
    assert all(row['repeat'] >= 0 and not row['warmup'] for row in manifest['samples'])
    assert manifest['scores_are_human_only']
    assert len((tmp_path / 'evaluation/human_scores.csv').read_text().splitlines()) == 1


def test_all_requested_model_families_have_distinct_configs():
    root = Path(__file__).parent / 'configs/models'
    required = ['kitten-2-pico', 'kitten-2-nano', 'kitten-2-mini', 'kitten-2-ternary',
                'kokoro', 'piper', 'supertonic3', 'pocket', 'chatterbox-v3', 'omnivoice']
    configs = [json.loads((root / f'{name}.json').read_text()) for name in required]
    assert len({c['id'] for c in configs}) == len(configs)
    assert all(c['adapter'].startswith('benchmarks.tts.adapters.') for c in configs)


def test_ternary_does_not_pretend_to_support_intense_laughter_or_internal_emotion_changes():
    from benchmarks.tts.adapters.kitten_ternary import Adapter
    adapter = Adapter('/not-loaded')
    adapter.voices = {'pt': 'PortugueseGrandpaFarm', 'en': 'Bruno'}
    with pytest.raises(UnsupportedControl):
        adapter.synthesize('', 'pt-br', event='intense_laughter')
    with pytest.raises(UnsupportedControl):
        adapter.synthesize('First. Next.', 'en', emotion_sequence=['anxious', 'happy'])
    assert adapter.metadata()['native_pitch_control'] == 'UNSUPPORTED'


def test_worker_preserves_reruns_and_unicode_after_runtime_changes_locale(tmp_path, monkeypatch):
    """Exercise output writing: prior failures lost rows or overwrote smoke WAVs."""
    import locale
    import types
    import numpy as np
    from benchmarks.tts.scripts import worker
    from benchmarks.tts.adapters.base import AudioResult

    class FakeAdapter:
        def __init__(self, *args, **kwargs):
            pass

        def load(self):
            pass

        def metadata(self):
            return {'scope': 'test double, no TTS inference'}

        def synthesize(self, **kwargs):
            # Chatterbox's phonemizer may change the default file encoding.
            locale.setlocale(locale.LC_ALL, 'C')
            return AudioResult(np.linspace(-0.1, 0.1, 1000), 24000)

        def close(self):
            pass

    (tmp_path / 'metrics').mkdir()
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'id': 'test-only', 'adapter': 'fake.adapter'}))
    monkeypatch.setattr(worker, 'BENCH', tmp_path)
    actual_import = worker.importlib.import_module
    monkeypatch.setattr(worker.importlib, 'import_module', lambda name: types.SimpleNamespace(Adapter=FakeAdapter) if name == 'fake.adapter' else actual_import(name))
    monkeypatch.setattr(worker.sys, 'argv', ['worker', '--config', str(config), '--phase', 'smoke'])
    previous_locale = locale.setlocale(locale.LC_ALL)
    try:
        assert worker.main() == 0
        assert worker.main() == 0
    finally:
        locale.setlocale(locale.LC_ALL, previous_locale)
    paths = list((tmp_path / 'audio').rglob('*.wav'))
    assert len(paths) == 4
    rows = [json.loads(line) for path in (tmp_path / 'metrics').glob('*.jsonl') for line in path.read_text(encoding='utf-8').splitlines()]
    generated = [row for row in rows if row['kind'] == 'audio']
    assert len(generated) == 4 and all(row['status'] == 'PASS' for row in generated)
    assert any('café' in row['text'] for row in generated)
    assert len({row['audio'] for row in generated}) == 4
