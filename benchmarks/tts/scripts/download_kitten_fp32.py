"""Only official pinned PT/EN float32 PyTorch weights; no load or inference."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import hf_hub_download
root=Path(__file__).resolve().parents[1]
revisions={'pico':'a5632deac7d92f6178db814d933eba746a97f2dc','nano':'0843ae614780b04e4260c91b601e374c4b81250d','mini':'8e89ae2a718ee4bb893c67d67657e520e6112faf'}
files=[]
for family,revision in revisions.items():
 folder=root/'models'/('kitten-2-'+family)
 config=json.loads((folder/'config.json').read_text())
 for name in sorted({config['languages'][lang]['weights_file'] for lang in ['en','pt']}):
  hf_hub_download('KittenML/kitten-tts-2-'+family,name,revision=revision,local_dir=folder)
  path=folder/name
  h=hashlib.sha256()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
  files.append({'path':str(path.relative_to(root)), 'bytes':path.stat().st_size,'sha256':h.hexdigest(),'revision':revision,'precision':'officialPyTorchfloat32'})
(root/'research/kitten-fp32-files.json').write_text(json.dumps(files,indent=2)+'\n')
print('Pinned official FP32 weights downloaded; no model loaded or inference executed')
