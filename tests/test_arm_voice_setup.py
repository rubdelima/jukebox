import hashlib
import json

import pytest

from benchmarks.tts.scripts.setup_arm_small import localize_pocket_config, validate_assets


def test_pocket_localization_replaces_only_locations_and_removes_network_fallback(tmp_path):
    template = ('weights_path: hf://gated/model@revision\n'
                'weights_path_without_voice_cloning: hf://public/model@revision\n'
                'default_temperature: 0.3\nflow_lm:\n  lookup_table:\n'
                '    tokenizer_path: hf://public/tokenizer@revision\n'
                '    n_bins: 4000\n')
    result = localize_pocket_config(template, tmp_path / 'directory with spaces')
    assert 'hf://' not in result
    assert 'without_voice_cloning' not in result
    assert 'default_temperature: 0.3' in result
    assert '    n_bins: 4000' in result
    assert 'weights_path: ' + json.dumps(str(tmp_path / 'directory with spaces/model.safetensors')) in result


def test_transfer_validator_checks_only_selected_model_and_hash(tmp_path):
    content = b'exact copied bytes'
    path = tmp_path / 'pocket/portuguese/model.safetensors'
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    manifest = {'files': [
        {'path': 'pocket/portuguese/model.safetensors', 'bytes': len(content),
         'sha256': hashlib.sha256(content).hexdigest()},
        {'path': 'supertonic3/missing.onnx', 'bytes': 10, 'sha256': 'unused'}]}
    assert validate_assets(tmp_path, manifest, ['pocket'], True) == ['pocket/portuguese/model.safetensors']
    path.write_bytes(b'changed file bytes')
    with pytest.raises(ValueError, match='hash mismatch'):
        validate_assets(tmp_path, manifest, ['pocket'], True)


def test_transfer_validator_rejects_partial_file_before_runtime_load(tmp_path):
    manifest = {'files': [{'path': 'supertonic3/missing.onnx', 'bytes': 10, 'sha256': 'unused'}]}
    with pytest.raises(ValueError, match='Missing/incomplete'):
        validate_assets(tmp_path, manifest, ['supertonic3'])
