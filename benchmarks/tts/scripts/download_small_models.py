"""Pinned weight downloads only. No model construction, loading or inference."""
import json
from pathlib import Path
from urllib.request import urlopen
from huggingface_hub import snapshot_download, hf_hub_download

root = Path(__file__).resolve().parents[1] / 'models'
root.mkdir(exist_ok=True)
revisions = {
    'pico': 'a5632deac7d92f6178db814d933eba746a97f2dc',
    'nano': '0843ae614780b04e4260c91b601e374c4b81250d',
    'mini': '8e89ae2a718ee4bb893c67d67657e520e6112faf',
}
for family, revision in revisions.items():
    graphs = ([f'kitten_tts_2_{family}_{lang}_{q}.onnx' for lang in ['en', 'pt'] for q in ['int4']]
              if family != 'mini' else ['kitten_tts_2_mini_int4.onnx'])
    snapshot_download('KittenML/kitten-tts-2-' + family, revision=revision,
                      local_dir=root / ('kitten-2-' + family),
                      allow_patterns=['config.json', 'vocab.json', 'voices_en.npz', 'voices_pt.npz', 'g2p/*', *graphs])
# Community conversion of official Kokoro v1.0; actual int8 graph is 114,119,327 B.
folder = root / 'kokoro-82m-int8'
folder.mkdir(exist_ok=True)
for name in ['kokoro-v1.0.int8.onnx', 'voices-v1.0.bin']:
    path = folder / name
    if not path.exists():
        with urlopen('https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/' + name) as src, path.open('wb') as dst:
            while data := src.read(1024 * 1024):
                dst.write(data)
folder = root / 'piper-medium'
folder.mkdir(exist_ok=True)
for voice, prefix in [('pt_BR-jeff-medium', 'pt/pt_BR/jeff/medium'),
                      ('en_US-ryan-medium', 'en/en_US/ryan/medium')]:
    for suffix in ['.onnx', '.onnx.json']:
        hf_hub_download('rhasspy/piper-voices', prefix + '/' + voice + suffix,
                        revision='9642c3d66c983be64ac78d7c95eaa30aee17f638', local_dir=folder)
        source = folder / prefix / (voice + suffix)
        target = folder / (voice + suffix)
        if not target.exists():
            target.symlink_to(source.relative_to(folder))
manifest = []
import hashlib
for file in sorted(root.rglob('*')):
    if file.is_file() and '.cache' not in file.parts:
        h = hashlib.sha256()
        with file.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(block)
        manifest.append({'path': str(file.relative_to(root)), 'bytes': file.stat().st_size, 'sha256': h.hexdigest()})
(root.parent / 'research/small-models-files.json').write_text(json.dumps(manifest, indent=2) + '\n')
print('Downloaded pinned assets; no model loaded or inference executed.')
