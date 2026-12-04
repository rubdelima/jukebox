"""Generate a measured technical report, without ranking perceived quality."""
from collections import Counter
import csv
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = [json.loads(line) for p in sorted((ROOT/'metrics').glob('*.jsonl')) for line in p.read_text().splitlines() if line.strip()]
    audio = [r for r in rows if r.get('kind') == 'audio' and r.get('status') == 'PASS']
    measured = [r for r in audio if r.get('phase') == 'timing' and not r.get('warmup')]
    summary = list(csv.DictReader((ROOT/'metrics/summary.csv').open()))
    capabilities = list(csv.DictReader((ROOT/'metrics/capabilities.csv').open())) if (ROOT/'metrics/capabilities.csv').exists() else []
    lines = ['# Benchmark local de TTS — resultados medidos', '', 'Etapa atual: seleção inicial de vozes, com 10 áudios portugueses (aproximadamente 84 segundos) na página principal. A bateria extensa foi interrompida e a cobertura computacional abaixo é parcial. Testes ainda não executados permanecem NOT_TESTED. Inglês e emoções ficam para as vozes escolhidas pelo usuário.', '',
             'Inferência realizada exclusivamente no notebook. Nenhum experimento na Orange Pi ou no Artemis. Áudios originais preservados, sem normalização externa, filtro ou efeitos. Nenhuma nota subjetiva foi atribuída.', '',
             f'{len(audio)} gerações tecnicamente válidas registradas; {len(measured)} medições aquecidas; {len(set(r["audio"] for r in audio))} caminhos de áudio distintos. PASS significa geração/arquivo válido, não aprovação perceptiva.', '',
             '## Frase de 20 palavras · CPU e CUDA', '',
             'Mediana de três repetições após um aquecimento por texto/configuração. Valores de smoke não entram nesta tabela. Valores ausentes ainda não foram medidos ou falharam; consulte os registros individuais.', '',
             '| Modelo | Dispositivo | Threads | Idioma | n | Geração (s), mediana [mín–máx] | Áudio (s) | RTF | Primeiro trecho nativo (s) |',
             '|---|---|---:|---|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['scenario_id'] != 'BASE' or r['phase'] != 'timing' or r['condition'] != 'neutral':
            continue
        f = lambda key: f'{float(r[key]):.3f}' if r.get(key) else '—'
        lines.append(f'| {r["model"]} | {r["device"]} | {r["threads"]} | {r["language"]} | {r["n"]} | {f("generation_s_median")} [{f("generation_s_min")}–{f("generation_s_max")}] | {f("audio_duration_s_median")} | {f("rtf_median")} | {f("first_audio_s_median")} |')
    lines += ['', '## Cobertura e limitações', '', '| Modelo | Áudios CPU | Áudios CUDA | Falhas registradas | Sem suporte |', '|---|---:|---:|---:|---:|']
    for model in sorted(set(r.get('model','') for r in rows)):
        subset = [r for r in rows if r.get('model') == model]
        lines.append(f'| {model} | {sum(r.get("kind")=="audio" and r.get("status")=="PASS" and r.get("device")=="cpu" for r in subset)} | {sum(r.get("kind")=="audio" and r.get("status")=="PASS" and str(r.get("device", "")).startswith("cuda") for r in subset)} | {sum(r.get("status")=="FAIL" for r in subset)} | {sum(r.get("status")=="UNSUPPORTED" for r in subset)} |')
    lines += ['', 'As tentativas iniciais e seus erros ficam preservados: correção do registrador de repetições/UTF-8 do harness, instalação de soundfile/click, ajuste do runtime ONNX CUDA 12 e demais falhas constam nos logs. Alguns WAVs de smoke inicial foram sobrescritos antes da inclusão de UUID nos nomes; eles não são a bateria de medição. Todas as gerações da bateria usam nomes únicos. Não trate uma falha corrigida na preparação como incapacidade permanente do modelo.', '',
              '## Interpretação das medições', '',
              '- `load_s`: carregamento do modelo em processo novo, com pesos já no disco; exclui inicialização do Python/importações. Cache do sistema operacional não foi limpo. Não é uma medição de download nem de boot.',
              '- `cold_start_s`: carga mais primeira síntese do processo. Aquecimentos também são preservados (`repeat=-1`); não entram nas estatísticas aquecidas.',
              '- `generation_s`: obtenção da forma de onda completa; inclui preparação de referência quando ela ocorre nesta chamada. `reference_preparation_s` e `synthesis_excluding_reference_s` separam os custos. Pocket prepara estados de voz durante `load`, com duração registrada no metadata.',
              '- `first_audio_s`: primeiro trecho efetivamente devolvido pelo iterador nativo. Não há número fabricado para APIs que retornam o áudio inteiro. Streaming por sentença/bloco não equivale a streaming contínuo de pequenos frames; a unidade está em `extra.streaming_unit`.',
              '- `process_peak_rss_bytes`: pico amostrado a cada 50 ms do processo e filhos, desde a carga; é cumulativo por configuração, inclui o runtime Python, não somente pesos ou um pedido isolado. RSS pode contar páginas compartilhadas.',
              '- `peak_vram_bytes`: memória GPU do processo, amostrada via NVML; `torch_peak_allocated_bytes` é uma medida distinta do alocador Torch. Valor ausente significa não medido.',
              '- A CPU Intel i7-13650HX possui núcleos P/E; o sistema escolhe a afinidade. Aplicações de desktop continuam ativas. Resultados são observações deste notebook, sem equivalência direta com ARM.',
              '- WAVs float32 preservam as amostras retornadas. Segmentação, vocoder e watermark próprios do runtime continuam identificados; não há correção externa de qualidade.', '',
              '## Voz, emoção e eventos', '',
              'Identidades de preset ficam fixas por idioma. OmniVoice e Chatterbox usam uma referência sintética M1 do Supertonic, com transcrição, hash e licença em `references/`; isso não equivale a verificar perceptivamente idade, sotaque ou semelhança. Pocket usa estados de voz oficiais sem nova clonagem; Charles tem metadados primários de adulto masculino, enquanto a licença/consentimento específico da gravação original de Rafael não foi estabelecida independentemente (ver `reference_provenance_audit.md`); o checkpoint com clonagem exige condições de acesso distintas. Não há conjunto autorizado de gravações emocionais da mesma pessoa para comparar clonagem por estilo: esta parte é BLOCKED por ausência de referências apropriadas.', '',
              'Emoções sem mecanismo oficial são UNSUPPORTED, inclusive quando o texto pode induzir espontaneamente uma entonação. S08 é geração única orientada pelo conteúdo; transições emocionais internas controladas não são documentadas nos runtimes selecionados. Velocidade/temperatura/expressividade não são convertidas em nomes de emoções. Risada intensa não é obtida pela repetição artificial de uma tag. A realização acústica de tags, sussurro e a possibilidade de pronunciá-las literalmente aguardam sua escuta; geração técnica não resolve essa avaliação.', '',
              '## Avaliação e próxima etapa', '',
              'Abra `python3 benchmarks/tts/scripts/serve.py` e acesse http://127.0.0.1:8877. Filtre idioma, cenário e emoção. O modo cego esconde nomes/configuração/métricas e embaralha amostras; o áudio é servido por ID opaco. A interface privilegia CPU/4 threads na escuta comparativa; em modo identificado, o seletor de execução permite ouvir também outras threads, CUDA e todas as repetições. Notas são guardadas neste navegador e exportadas em CSV/JSON; `evaluation/human_scores.csv` começa somente com cabeçalho.', '',
              'Não foi escolhido vencedor. A lista documental para a futura Orange Pi está em [arm_feasibility.md](arm_feasibility.md); primeiro selecione as vozes pela escuta. RTF abaixo de 1 no notebook não demonstra RTF abaixo de 1 na placa. Não há backend A733 NPU implementado ou testado.', '',
              '## Artefatos e fontes', '',
              '- `metrics/runs.csv`: todas as medições individuais e estados; JSONL original por processo.',
              '- `metrics/summary.csv`: mediana/mínimo/máximo sem aquecimento e sem mistura de dispositivos, threads ou fases.',
              '- `metrics/capabilities.csv`, `research/*.json`: capacidades documentadas e fontes oficiais fixadas; elegibilidade documental separada da inferência.',
              '- `configs/models/`, locks de dependências, scripts `setup_*` e `prepare_*`: preparação reproduzível e configurações exatas.',
              '- `configs/hardware.json` e `configs/protocol_source.md`: máquina e protocolo original.',
              '- `audio/`, `evaluation/manifest.json`, `logs/`: originais, catálogo e evidência de execução.', '']
    (ROOT/'reports/benchmark_report.md').write_text('\n'.join(lines))
    print(f'Report updated: {len(audio)} successful generations, {len(measured)} warm measurements')


if __name__ == '__main__':
    main()
