# Benchmark local de TTS — resultados medidos

Etapa atual: seleção inicial de vozes, com 10 áudios portugueses (aproximadamente 84 segundos) na página principal. A bateria extensa foi interrompida e a cobertura computacional abaixo é parcial. Testes ainda não executados permanecem NOT_TESTED. Inglês e emoções ficam para as vozes escolhidas pelo usuário.

Inferência realizada exclusivamente no notebook. Nenhum experimento na Orange Pi ou no Artemis. Áudios originais preservados, sem normalização externa, filtro ou efeitos. Nenhuma nota subjetiva foi atribuída.

1247 gerações tecnicamente válidas registradas; 819 medições aquecidas; 1244 caminhos de áudio distintos. PASS significa geração/arquivo válido, não aprovação perceptiva.

## Frase de 20 palavras · CPU e CUDA

Mediana de três repetições após um aquecimento por texto/configuração. Valores de smoke não entram nesta tabela. Valores ausentes ainda não foram medidos ou falharam; consulte os registros individuais.

| Modelo | Dispositivo | Threads | Idioma | n | Geração (s), mediana [mín–máx] | Áudio (s) | RTF | Primeiro trecho nativo (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| kitten-2-mini | cpu | 2 | pt-br | 3 | 2.727 [2.720–2.883] | 7.750 | 0.352 | 2.727 |
| kitten-2-mini | cpu | 2 | en | 3 | 2.389 [2.389–2.416] | 6.775 | 0.353 | 2.389 |
| kitten-2-mini | cpu | 4 | pt-br | 3 | 1.925 [1.812–1.965] | 7.750 | 0.248 | 1.925 |
| kitten-2-mini | cpu | 4 | en | 3 | 1.719 [1.664–1.739] | 6.775 | 0.254 | 1.719 |
| kitten-2-mini | cpu | 8 | pt-br | 3 | 1.608 [1.588–1.653] | 7.750 | 0.208 | 1.608 |
| kitten-2-mini | cpu | 8 | en | 3 | 1.473 [1.467–1.511] | 6.775 | 0.217 | 1.473 |
| kitten-2-nano | cpu | 2 | pt-br | 3 | 0.546 [0.532–0.549] | 8.725 | 0.063 | 0.546 |
| kitten-2-nano | cpu | 2 | en | 3 | 0.453 [0.441–0.453] | 7.350 | 0.062 | 0.453 |
| kitten-2-nano | cpu | 4 | pt-br | 3 | 0.384 [0.383–0.390] | 8.725 | 0.044 | 0.384 |
| kitten-2-nano | cpu | 4 | en | 3 | 0.326 [0.322–0.330] | 7.350 | 0.044 | 0.326 |
| kitten-2-nano | cpu | 8 | pt-br | 3 | 0.373 [0.349–0.375] | 8.725 | 0.043 | 0.373 |
| kitten-2-nano | cpu | 8 | en | 3 | 0.304 [0.296–0.310] | 7.350 | 0.041 | 0.304 |
| kitten-2-pico | cpu | 2 | pt-br | 3 | 0.270 [0.266–0.277] | 7.950 | 0.034 | 0.270 |
| kitten-2-pico | cpu | 2 | en | 3 | 0.227 [0.223–0.228] | 6.850 | 0.033 | 0.227 |
| kitten-2-pico | cpu | 4 | pt-br | 3 | 0.198 [0.197–0.203] | 7.950 | 0.025 | 0.198 |
| kitten-2-pico | cpu | 4 | en | 3 | 0.172 [0.171–0.173] | 6.850 | 0.025 | 0.172 |
| kitten-2-pico | cpu | 8 | pt-br | 3 | 0.175 [0.174–0.196] | 7.950 | 0.022 | 0.175 |
| kitten-2-pico | cpu | 8 | en | 3 | 0.161 [0.159–0.163] | 6.850 | 0.024 | 0.161 |
| kitten-2-ternary-cpp | cpu | 2 | pt-br | 3 | 16.256 [16.033–16.492] | 10.040 | 1.619 | — |
| kitten-2-ternary-cpp | cpu | 2 | en | 3 | 12.553 [12.374–12.558] | 7.640 | 1.643 | — |
| kitten-2-ternary-cpp | cpu | 4 | pt-br | 3 | 11.021 [11.017–11.163] | 10.640 | 1.036 | — |
| piper | cpu | 2 | pt-br | 3 | 0.273 [0.264–0.298] | 7.767 | 0.035 | 0.273 |
| piper | cpu | 2 | en | 3 | 0.217 [0.204–0.230] | 5.805 | 0.037 | 0.217 |
| pocket | cuda:0 | 4 | pt-br | 3 | 0.638 [0.632–0.722] | 7.440 | 0.088 | 0.027 |
| pocket | cuda:0 | 4 | en | 3 | 0.508 [0.468–0.509] | 5.840 | 0.084 | 0.038 |

## Cobertura e limitações

| Modelo | Áudios CPU | Áudios CUDA | Falhas registradas | Sem suporte |
|---|---:|---:|---:|---:|
| chatterbox-v3 | 2 | 0 | 0 | 0 |
| chatterbox-v3-cuda | 0 | 0 | 1 | 0 |
| kitten-2-mini | 292 | 0 | 3 | 44 |
| kitten-2-mini-cuda | 0 | 0 | 2 | 0 |
| kitten-2-nano | 292 | 0 | 5 | 44 |
| kitten-2-nano-cuda | 0 | 0 | 1 | 0 |
| kitten-2-pico | 292 | 2 | 4 | 44 |
| kitten-2-pico-cuda | 0 | 0 | 2 | 0 |
| kitten-2-ternary | 2 | 2 | 0 | 0 |
| kitten-2-ternary-cpp | 157 | 0 | 0 | 0 |
| kokoro | 2 | 0 | 2 | 0 |
| kokoro-cuda | 0 | 0 | 1 | 0 |
| omnivoice | 2 | 0 | 0 | 0 |
| omnivoice-cuda | 0 | 2 | 0 | 0 |
| omnivoice-int8 | 2 | 0 | 0 | 0 |
| piper | 90 | 2 | 2 | 0 |
| piper-cuda | 0 | 0 | 1 | 0 |
| pocket | 2 | 90 | 1 | 0 |
| pocket-int8 | 2 | 0 | 0 | 0 |
| pocket-temp-04 | 8 | 0 | 0 | 0 |
| pocket24l | 2 | 0 | 0 | 0 |
| supertonic3 | 2 | 0 | 1 | 0 |

As tentativas iniciais e seus erros ficam preservados: correção do registrador de repetições/UTF-8 do harness, instalação de soundfile/click, ajuste do runtime ONNX CUDA 12 e demais falhas constam nos logs. Alguns WAVs de smoke inicial foram sobrescritos antes da inclusão de UUID nos nomes; eles não são a bateria de medição. Todas as gerações da bateria usam nomes únicos. Não trate uma falha corrigida na preparação como incapacidade permanente do modelo.

## Interpretação das medições

- `load_s`: carregamento do modelo em processo novo, com pesos já no disco; exclui inicialização do Python/importações. Cache do sistema operacional não foi limpo. Não é uma medição de download nem de boot.
- `cold_start_s`: carga mais primeira síntese do processo. Aquecimentos também são preservados (`repeat=-1`); não entram nas estatísticas aquecidas.
- `generation_s`: obtenção da forma de onda completa; inclui preparação de referência quando ela ocorre nesta chamada. `reference_preparation_s` e `synthesis_excluding_reference_s` separam os custos. Pocket prepara estados de voz durante `load`, com duração registrada no metadata.
- `first_audio_s`: primeiro trecho efetivamente devolvido pelo iterador nativo. Não há número fabricado para APIs que retornam o áudio inteiro. Streaming por sentença/bloco não equivale a streaming contínuo de pequenos frames; a unidade está em `extra.streaming_unit`.
- `process_peak_rss_bytes`: pico amostrado a cada 50 ms do processo e filhos, desde a carga; é cumulativo por configuração, inclui o runtime Python, não somente pesos ou um pedido isolado. RSS pode contar páginas compartilhadas.
- `peak_vram_bytes`: memória GPU do processo, amostrada via NVML; `torch_peak_allocated_bytes` é uma medida distinta do alocador Torch. Valor ausente significa não medido.
- A CPU Intel i7-13650HX possui núcleos P/E; o sistema escolhe a afinidade. Aplicações de desktop continuam ativas. Resultados são observações deste notebook, sem equivalência direta com ARM.
- WAVs float32 preservam as amostras retornadas. Segmentação, vocoder e watermark próprios do runtime continuam identificados; não há correção externa de qualidade.

## Voz, emoção e eventos

Identidades de preset ficam fixas por idioma. OmniVoice e Chatterbox usam uma referência sintética M1 do Supertonic, com transcrição, hash e licença em `references/`; isso não equivale a verificar perceptivamente idade, sotaque ou semelhança. Pocket usa estados de voz oficiais sem nova clonagem; Charles tem metadados primários de adulto masculino, enquanto a licença/consentimento específico da gravação original de Rafael não foi estabelecida independentemente (ver `reference_provenance_audit.md`); o checkpoint com clonagem exige condições de acesso distintas. Não há conjunto autorizado de gravações emocionais da mesma pessoa para comparar clonagem por estilo: esta parte é BLOCKED por ausência de referências apropriadas.

Emoções sem mecanismo oficial são UNSUPPORTED, inclusive quando o texto pode induzir espontaneamente uma entonação. S08 é geração única orientada pelo conteúdo; transições emocionais internas controladas não são documentadas nos runtimes selecionados. Velocidade/temperatura/expressividade não são convertidas em nomes de emoções. Risada intensa não é obtida pela repetição artificial de uma tag. A realização acústica de tags, sussurro e a possibilidade de pronunciá-las literalmente aguardam sua escuta; geração técnica não resolve essa avaliação.

## Avaliação e próxima etapa

Abra `python3 benchmarks/tts/scripts/serve.py` e acesse http://127.0.0.1:8877. Filtre idioma, cenário e emoção. O modo cego esconde nomes/configuração/métricas e embaralha amostras; o áudio é servido por ID opaco. A interface privilegia CPU/4 threads na escuta comparativa; em modo identificado, o seletor de execução permite ouvir também outras threads, CUDA e todas as repetições. Notas são guardadas neste navegador e exportadas em CSV/JSON; `evaluation/human_scores.csv` começa somente com cabeçalho.

Não foi escolhido vencedor. A lista documental para a futura Orange Pi está em [arm_feasibility.md](arm_feasibility.md); primeiro selecione as vozes pela escuta. RTF abaixo de 1 no notebook não demonstra RTF abaixo de 1 na placa. Não há backend A733 NPU implementado ou testado.

## Artefatos e fontes

- `metrics/runs.csv`: todas as medições individuais e estados; JSONL original por processo.
- `metrics/summary.csv`: mediana/mínimo/máximo sem aquecimento e sem mistura de dispositivos, threads ou fases.
- `metrics/capabilities.csv`, `research/*.json`: capacidades documentadas e fontes oficiais fixadas; elegibilidade documental separada da inferência.
- `configs/models/`, locks de dependências, scripts `setup_*` e `prepare_*`: preparação reproduzível e configurações exatas.
- `configs/hardware.json` e `configs/protocol_source.md`: máquina e protocolo original.
- `audio/`, `evaluation/manifest.json`, `logs/`: originais, catálogo e evidência de execução.
