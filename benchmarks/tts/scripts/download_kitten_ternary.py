"""Pinned compact Ternary + mandatory1.065GB codec download; no construction/inference."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download,hf_hub_download
root=Path(__file__).resolve().parents[1]/'models/kitten-2-ternary'
revision='c93cb7c271baa51d9ae8204d5277988906f235a2'
# Built-in voices.json includes115voices but only2exact selected identities are downloaded.
snapshot_download('KittenML/kitten-tts-2',revision=revision,local_dir=root,
    allow_patterns=['config.json','LICENSE.md','lm/*.json','lm/*.txt','lm/model-tl2-emb4.safetensors',
                    'decoders/student_w4.pt','speaker/*','voices/voices.json'])
voices=json.loads((root/'voices/voices.json').read_text())
for name in ['Bruno','PortugueseGrandpaFarm']:
    for kind in ['reference','artifacts']:
        hf_hub_download('KittenML/kitten-tts-2','voices/'+voices[name][kind],revision=revision,local_dir=root)
cache=root/'auxiliary-cache'
aux_revision='749d1c1a46eb10492095d68fbcf55691ccf137cd'
hf_hub_download('ResembleAI/chatterbox-turbo','s3gen_meanflow.safetensors',revision=aux_revision,cache_dir=cache)
# Official codec asks for main without revision. Pin its offline cache reference to
# our audited snapshot; execute benchmark with HF_HUB_OFFLINE=1 to prevent drift.
ref=cache/'models--ResembleAI--chatterbox-turbo/refs/main'
ref.parent.mkdir(parents=True,exist_ok=True)
ref.write_text(aux_revision)
files=[]
for p in root.rglob('*'):
    if p.is_file() and '.cache' not in p.parts:
        h=hashlib.sha256()
        with p.open('rb') as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
        files.append({'path':str(p.relative_to(root)),'bytes':p.stat().st_size,'sha256':h.hexdigest()})
(root.parents[1]/'research/kitten-ternary-files.json').write_text(json.dumps(files,indent=2)+'\n')
print('Pinned compact Ternary and codec downloaded; no model loaded/inference executed')
