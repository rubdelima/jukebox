"""Merge documentary capabilities; no model imports, inference, or run-log reads.

Re-run after research JSON changes. Unknown measurements stay blank. CSV status
columns use PASS/FAIL/UNSUPPORTED/BLOCKED/NOT_TESTED only.
"""
import csv
import copy
import json
from pathlib import Path

B = Path(__file__).resolve().parents[1]
STATES = {'PASS', 'FAIL', 'UNSUPPORTED', 'BLOCKED', 'NOT_TESTED'}
CONDITIONS = ['neutral', 'calm', 'happy', 'excited', 'sad', 'angry', 'anxious', 'surprised',
              'whisper', 'sleepy', 'sarcastic', 'serious']


def read(name):
    return json.loads((B / 'research' / name).read_text())


def links(urls):
    return ' '.join(f'[Fonte {i+1}]({url})' for i, url in enumerate(dict.fromkeys(urls)))


def build_rows():
    small = read('small_models.json')['models']
    reference = read('chatterbox_reference.json')
    sp = read('supertonic_pocket.json')
    arm_sp = read('arm_supertonic_pocket.json')
    arm_ref = read('arm_feasibility_reference.json')
    ort = arm_sp['sources']['ort_python_platforms']
    rows = []
    for m in small:
        ident = {'kokoro-82m-int8': 'kokoro', 'piper-medium': 'piper'}.get(m['id'], m['id'])
        ternary = ident == 'kitten-2-ternary'
        selected = m.get('selected_variant', {})
        graph = m.get('model_graph_bytes_pt_en', m.get('graph_bytes'))
        if ternary:
            primary_bytes = selected.get('lm_bytes')
            auxiliary_bytes = selected.get('student_decoder_bytes', 0) + m['auxiliary_codec']['bytes']
            note = 'Published 1.7B LM label; full LM+decoder+codec parameter count unavailable. Selected emb4 LM + student_w4 decoder + mandatory auxiliary codec; LM expands to BF16 in Python.'
        elif ident == 'piper':
            primary_bytes, auxiliary_bytes = 2 * 63221984, None
            note = 'Two distinct monolingual ONNX graphs, 63,221,984 bytes each. Parameter count not documented; do not infer it from bytes.'
        else:
            primary_bytes, auxiliary_bytes = graph, m.get('voice_pack_bytes')
            note = 'Published model-size label, not measured full pipeline parameter count. ONNX graph bytes omit frontend/config/voice assets.'
        native = m.get('native_conditions', list(m.get('requested_condition_mapping', {})))
        rows.append(dict(id=ident, name=m['id'], acoustic_status='NOT_TESTED', language_status='PASS',
                         languages=m['languages'], pt_br_documentation=m.get('pt_br_status', 'Explicit pt-BR voice catalog'),
                         runtime=m['runtime'], parameter_primary_published=m.get('parameters'),
                         parameter_primary_exact=None, parameter_full_pipeline_exact=None,
                         parameter_accounting=note, weights_primary_bytes=primary_bytes,
                         weights_auxiliary_bytes=auxiliary_bytes, weights_selected_total_bytes=None,
                         quantization=m.get('quantization', {'selected': selected, 'available': m.get('quantizations')}),
                         voices=m.get('voices', selected.get('voices')), native_condition_status={k: 'PASS' if k in native else 'UNSUPPORTED' for k in CONDITIONS},
                         native_events=m.get('native_events', m.get('native_event_tags', [])),
                         native_controls=m.get('native_controls', []), streaming=m.get('streaming', 'Native chunk streaming; see adapter/official source'),
                         arm_classification='low' if ternary else 'high', arm_execution_status='NOT_TESTED',
                         arm_reason=m['arm_feasibility']['assessment'],
                         source_urls=m['sources'] + m['arm_feasibility'].get('evidence', []) + [ort]))
    for m in sp['models']:
        pocket = m['id'] == 'pocket'
        variants = ['pocket', 'pocket24l'] if pocket else ['supertonic3']
        for ident in variants:
            larger = ident == 'pocket24l'
            counts = m.get('parameters', {}).get('checkpoint_tensor_scalars', {})
            primary = {'pt': counts.get('portuguese_24l' if larger else 'portuguese'), 'en': counts.get('english')} if pocket else None
            row = dict(id=ident, name='Pocket TTS Portuguese 24l + English 6l' if larger else m['name'],
                       acoustic_status='NOT_TESTED', language_status='PASS', languages=['pt', 'en'],
                       pt_br_documentation=m.get('language_note'), runtime=m.get('runtime', m['sdk']),
                       parameter_primary_published=m.get('parameters', {}).get('published_approx'),
                       parameter_primary_exact=None, checkpoint_tensor_scalars=primary, parameter_full_pipeline_exact=None,
                       parameter_accounting=('Per-language Safetensors header tensor scalars; BF16 storage, FP32 runtime. Includes tensors rather than verified trainable nn.Module count. Separate language models. Full frontend/runtime accounting is not model parameters.' if pocket else 'Published approximately 99M across four ONNX submodels; exact trainable count unmeasured. Same model serves both languages.'),
                       weights_primary_bytes=({'pt': 672178676 if larger else 219029196, 'en': 219029196} if pocket else {k:v for k,v in m['weights_bytes'].items() if k.endswith('.onnx')}),
                       weights_auxiliary_bytes=None,
                       weights_selected_total_bytes=(922871634 if larger else 450989578) if pocket else m['download_bytes'],
                       quantization=m.get('precision'), voices=m.get('voices', m.get('voice')),
                       native_condition_status=m['native_conditions'], native_events=m['native_events'],
                       native_controls=m['native_controls'], streaming=m['streaming'],
                       arm_classification='low' if larger else 'moderate', arm_execution_status='NOT_TESTED',
                       arm_reason=('Larger 24-layer Portuguese model has ~1.344GB FP32 tensor payload before runtime, English, OS and intermediates.' if larger else 'Official Linux ARM64 CPU runtime wheel exists; payload is modest relative to billion-parameter references, but runtime peak RAM and CPU latency are unmeasured.'),
                       source_urls=m['citations'] + [ort, arm_sp['sources']['torch_pypi'] if pocket else arm_sp['sources']['ort_pypi']])
            rows.append(row)
    arm_rows = {r['id']:r for r in arm_ref['models']}
    for m in reference['candidates']:
        omni = m['id'] == 'omnivoice_0_6b'
        ident = 'omnivoice' if omni else 'chatterbox-v3'
        native = ['neutral', 'whisper'] if omni else ['neutral']
        sources = [v for k,v in reference['sources'].items() if k.startswith('omni' if omni else 'chatterbox')]
        rows.append(dict(id=ident, name=m['name'], acoustic_status='NOT_TESTED', language_status='PASS',
                         languages=m['languages'], pt_br_documentation='Generic Portuguese; no specific pt-BR guarantee in selected multilingual checkpoint',
                         runtime=arm_rows[ident]['native_runtime'], parameter_primary_published=None if omni else m['parameter_count'],
                         parameter_primary_exact=m['parameter_count'] if omni else None, parameter_full_pipeline_exact=None,
                         parameter_accounting=m['parameter_count_basis'],
                         weights_primary_bytes=m['weight_files_bytes']['model.safetensors'] if omni else m['required_files_bytes']['t3_mtl23ls_v3.safetensors'],
                         weights_auxiliary_bytes=({'audio_tokenizer/model.safetensors': m['weight_files_bytes']['audio_tokenizer/model.safetensors']} if omni else {k:v for k,v in m['required_files_bytes'].items() if k != 't3_mtl23ls_v3.safetensors'}), weights_selected_total_bytes=m.get('weight_files_total_bytes', m.get('required_files_total_bytes')),
                         quantization=m['controls'].get('quantization', arm_rows[ident]['precision']),
                         voices=m['male_identity'], native_condition_status={k:'PASS' if k in native else 'UNSUPPORTED' for k in CONDITIONS},
                         native_events=m['controls'].get('nonverbal_tags'), native_controls=m['controls'], streaming=m['controls']['streaming'],
                         arm_classification='low', arm_execution_status='NOT_TESTED', arm_reason=arm_rows[ident]['memory_feasibility'], source_urls=sources))
    # Explicitly distinct runtime/quantization variants, never silently replacing baselines.
    for variant in read('cpu_variants.json')['variants']:
        base = next(row for row in rows if row['id'] == variant['base_id'])
        row = copy.deepcopy(base)
        row.update({key:value for key,value in variant.items() if key not in {'base_id', 'additional_sources'}})
        row['source_urls'] = variant.get('additional_sources', []) + row['source_urls']
        if variant['id'] == 'kitten-2-ternary-cpp':
            cpp = read('kitten_cpp_feasibility.json')
            manifest = {entry['path']:entry['bytes'] for entry in read('kitten-cpp-files.json')}
            asset_paths = ['cpp/model-tq2_1.gguf', 'cpp/student_w4/decoder.pt', 'cpp/student_w4/voices.json']
            row['weights_primary_bytes'] = manifest[asset_paths[0]]
            row['weights_auxiliary_bytes'] = {path:manifest[path] for path in asset_paths[1:]}
            row['weights_selected_total_bytes'] = sum(manifest[path] for path in asset_paths)
            row['asset_manifest'] = 'research/kitten-cpp-files.json (etag, executable and generated source excluded from model asset total)'
            row['source_urls'] = cpp['sources'] + base['source_urls']
        rows.append(row)
    return rows, arm_sp


def main():
    rows, arm = build_rows()
    assert len(rows) >= 14 and len({r['id'] for r in rows}) == len(rows)
    for row in rows:
        for key in ['acoustic_status', 'language_status', 'arm_execution_status']:
            assert row[key] in STATES
        assert set(row['native_condition_status'].values()) <= STATES
    (B/'metrics').mkdir(exist_ok=True)
    with (B/'metrics/capabilities.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})
    text = '''# Viabilidade documental na Orange Pi 4 Pro

Esta tabela reúne os 10 candidatos, Pocket de 24 camadas e variantes CPU explícitas: Pocket int8, OmniVoice int8 misto e Kitten Ternary C++. As classes **high/moderate/low/unknown** expressam prioridade documental para investigar o backend CPU selecionado em ARM64. Não são notas de voz, desempenho medido, garantia de caber na RAM ou previsão de tempo. Todos os resultados na Orange Pi continuam **NOT_TESTED** nesta etapa.

**high:** grafo pequeno e caminho CPU ARM64 documentado. **moderate:** caminho documentado, com memória/runtime maiores ou dependências adicionais. **low:** referência pesada ou expansão de pesos com risco relevante numa placa de 4GB. **unknown:** evidência insuficiente. A RAM real da placa deve ser conferida antes de aplicar a ressalva de 4GB.

| Modelo/configuração | Classe | Evidência e limite | Fontes primárias |
|---|---|---|---|
'''
    for row in rows:
        reason = row['arm_reason'].replace('|','/')
        text += f"| {row['id']} | {row['arm_classification']} | {reason} | {links(row['source_urls'][:1] + row['source_urls'][-1:] + [arm['sources']['ort_python_platforms'] if 'onnx' in row['runtime'].lower() else arm['sources']['torch_pypi']])} |\n"
    text += '''
## Compatibilidade e memória

Os metadados oficiais do PyPI oferecem `onnxruntime-1.32.0-cp312-cp312-manylinux_2_28_aarch64.whl` e `torch-2.8.0-cp312-cp312-manylinux_2_28_aarch64.whl`: CPython 3.12, Linux ARM64 e glibc 2.28 ou superior. Isto verifica a existência dos artefatos; as dependências completas e a execução no sistema da placa ainda precisam de validação. ''' + links([arm['sources']['ort_pypi'],arm['sources']['torch_pypi']]) + '''

Os bytes dos arquivos são armazenamento, não pico de RAM. Pocket 6l contém 109.502.146 escalares por idioma no checkpoint: aproximadamente 438MB por idioma quando materializados em FP32, antes de KV cache, Python, decoder, arenas e saída. O português 24l contém 336.068.290 escalares, aproximadamente 1,344GB em FP32; manter inglês junto acrescenta aproximadamente 438MB. Estes são limites do payload de tensores, não estimativas de RSS. Supertonic publica aproximadamente 99M parâmetros, mas seu pico de RAM também não pode ser inferido apenas dos arquivos. ''' + links([arm['sources']['pocket_api'],arm['sources']['super_card']]) + '''

O int8 nativo do Pocket seleciona QNNPACK em ARM64 no fallback `torch.ao`; quantiza atenção e FFN, preservando a rede de flow matching e o decoder Mimi em FP32. Não se transfere o ganho publicado em x86 para A733. ''' + links([arm['sources']['pocket_quantization']]) + '''

## NPU A733

A placa anuncia NPU de 3 TOPS. Os adaptadores selecionados usam ONNX Runtime CPU ou PyTorch CPU e não integram o backend Allwinner. A lista de execution providers do ONNX Runtime não apresenta um provider Allwinner; Rockchip RKNPU e Qualcomm QNN são backends de outros fabricantes. Portanto, o uso da NPU é **UNSUPPORTED nos adaptadores atuais**, sem concluir que conversão futura seja impossível. Driver, compilador, operadores, shapes, precisão, qualidade e eventuais fallbacks exigem investigação separada. TOPS não prevê a latência deste TTS. ''' + links([arm['sources']['orange_pi_manual'],arm['sources']['ort_providers']]) + '''

## Variantes CPU adicionais

Os baselines FP32/Python permanecem separados. OmniVoice int8 usa um helper local de quantização mista apenas no transformer, com codec FP32; não é um checkpoint int8 oficial nem uma promessa de suporte ARM. Pocket int8 usa o controle oficial de inicialização, preservando módulos não quantizados e os arquivos originais. As contagens da arquitetura original não equivalem ao número de parâmetros expostos após empacotamento.

Kitten Ternary C++ usa o fork oficial TQ2_1 GGML e decoder student_w4 CPU LibTorch, com host JSONL residente local. A carga real foi confirmada pelo coordenador; este relatório não inclui resultados de inferência. São necessários dois aquecimentos antes das três repetições medidas. O caminho escalar portátil não fornece evidência de kernel NEON otimizado ou de RTF na A733. RAM na placa permanece desconhecida, separada do risco de expansão BF16 da implementação Python.

## Contagem e comparação

`metrics/capabilities.csv` separa tamanho publicado, contagem exata disponível do modelo primário, contagem completa desconhecida e bytes de pesos/auxiliares. Campos vazios significam informação não estabelecida; nenhum número foi derivado dividindo tamanho de arquivo pela precisão. O número do OmniVoice exclui o tokenizador de áudio; o rótulo 0,5B do Chatterbox não substitui a contagem de seus submodelos. As variantes Tiny usam rótulos publicados; a contagem completa do pipeline continua desconhecida.

Esta geração não consulta logs de execução. Resultados medidos no notebook ficam em `metrics/runs.csv` e `metrics/summary.csv`, separados desta classificação documental. Não projetar RTF, TTFA, qualidade, temperatura ou memória da Orange Pi a partir deles.

Regenerar: `python3 benchmarks/tts/scripts/capabilities.py`.
'''
    (B/'reports').mkdir(exist_ok=True)
    (B/'reports/arm_feasibility.md').write_text(text)
    print(f'Wrote {len(rows)} documentary capability rows and ARM report; no inference.')


if __name__ == '__main__':
    main()
