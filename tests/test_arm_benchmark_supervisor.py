"""Pure supervisor logic tests: no child process, hardware read, or inference."""
from benchmarks.tts.scripts.benchmark_arm import (
    executable_path, measured_stage, stop_reason, summarize_worker_rows, temperatures,
)


def test_python_executable_keeps_virtual_environment_symlink(tmp_path):
    interpreter = tmp_path / 'env/bin/python'
    interpreter.parent.mkdir(parents=True)
    interpreter.symlink_to('/usr/bin/python3')
    assert executable_path('env/bin/python', tmp_path) == str(interpreter)


def test_only_measured_synthesis_state_is_included_in_warm_ram_peak():
    assert measured_stage({'stage': 'synthesizing', 'repeat': 0})
    assert measured_stage({'stage': 'synthesizing', 'repeat': 2})
    assert not measured_stage({'stage': 'synthesizing', 'repeat': -1})
    assert not measured_stage({'stage': 'loading', 'repeat': 0})
    assert not measured_stage({'stage': 'synthesizing', 'repeat': None})


def test_stop_thresholds_include_80c_and_actual_timeout():
    safe = {'temperature_max_c': 79.9, 'mem_available_bytes': 64 * 1024 * 1024}
    assert stop_reason(safe, 10, 80, 2400) is None
    assert stop_reason({**safe, 'temperature_max_c': 80}, 10, 80, 2400) == 'TEMPERATURE_LIMIT'
    assert stop_reason({**safe, 'mem_available_bytes': 64 * 1024 * 1024 - 1}, 10, 80, 2400) == 'MEMORY_AVAILABLE_LIMIT'
    assert stop_reason(safe, 2400, 80, 2400) == 'TIMEOUT'


def test_inference_summary_excludes_model_load_and_all_warmups():
    rows = [{'kind': 'load', 'status': 'PASS', 'load_s': 100}]
    for rep, seconds in [(-2, 90), (-1, 80), (0, 3), (1, 1), (2, 2)]:
        rows.append({'kind': 'audio', 'status': 'PASS', 'language': 'pt-br',
                     'scenario_id': 'BASE', 'repeat': rep, 'warmup': rep < 0,
                     'generation_s': seconds})
    result = summarize_worker_rows(rows)
    assert result['measured_repeats'] == [0, 1, 2]
    assert result['statistics']['generation_s'] == {'n': 3, 'min': 1, 'median': 2, 'max': 3}
    assert result['warmup_rows_excluded'] == 2
    assert result['load_records'][0]['load_s'] == 100


def test_thermal_max_uses_all_zones_and_preserves_source_names(tmp_path):
    for ident, milli in [(0, 41000), (1, 62000)]:
        zone = tmp_path / f'thermal_zone{ident}'
        zone.mkdir()
        (zone / 'temp').write_text(str(milli))
        (zone / 'type').write_text('sensor')
    (tmp_path / 'thermal_zone2').mkdir()
    values = temperatures(tmp_path)
    assert values == {'thermal_zone0:sensor': 41, 'thermal_zone1:sensor': 62}
    assert max(values.values()) == 62
