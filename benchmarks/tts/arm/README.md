# Orange Pi: resultados dos modelos selecionados

**Refrigeração variável:** o usuário informou que a bateria do ventilador acabou
durante os testes; as primeiras execuções tinham ventilação. O instante da mudança
é desconhecido. Os tempos abaixo são observações reais, mas a comparação entre
modelos e quantidades de threads é provisória. É preciso repetir com refrigeração
estável. A ausência de queda na frequência amostrada não exclui outros efeitos
do aquecimento. Não foi atribuído estado ligado/desligado a cada chamada.

Medições na Orange Pi 4 Pro A733, Linux ARM64, 4 GB de RAM. Oito threads,
afinidade nos oito núcleos (0–7), serviços existentes da placa mantidos ativos.
Uma frase BASE de 20 palavras em português, três chamadas medidas por modelo no
mesmo processo residente. Carga e aquecimento ficam fora do tempo de inferência.
Ternary C++ usa dois aquecimentos; os demais usam um.

| Modelo | Inferência: mediana (mín.–máx.), s | Áudio: mediana, s | Pico RAM na inferência, MB | Swap do processo, MB | Temperatura máxima, °C |
|---|---:|---:|---:|---:|---:|
| Supertonic 3 | 11.80 (10.95–32.68) | 9.47 | 571 | 0 | 82.6 |
| Kitten Mini INT4 | 17.69 (17.68–18.15) | 7.75 | 548 | 0 | 77.4 |
| Pocket TTS PT 6l | 38.84 (38.42–40.47) | 7.28 | 952 | 0 | 81.4 |
| Kitten Ternary C++ | BUILD_ABORTED_TEMPERATURE | — | — | — | — |
| Chatterbox Multilingual V3 | RESOURCE_BLOCKED | — | — | — | — |
| OmniVoice INT8 | RESOURCE_BLOCKED | — | — | — | — |

MB/GB são decimais. RAM é RSS do processo de inferência e seus filhos, incluindo
bibliotecas, pesos residentes e buffers. O pico durante chamadas medidas exclui
as fases de carga e aquecimento; `overall_peak_rss_bytes` registra também essas
fases. A temperatura máxima é da rodada inteira. Os CSVs têm frequência por
núcleo, CPU, temperaturas, RSS e swap a cada aproximadamente 200 ms. As primeiras
tentativas com corte em 80 °C foram interrompidas; as rodadas completas paralelas
usam corte em 90 °C. Os pontos passivos do kernel são 70/90 °C e o crítico é
110 °C, registrados em `hardware.json`. Isso não garante clock sustentado.

Os arquivos têm tamanho diferente da RAM: Supertonic soma 398,7 MB de assets;
Mini tem grafo INT4 de 47,5 MB mais pack de voz e configuração (54,3 MB no total);
Pocket PT tem 225,5 MB incluindo checkpoint BF16 e voz, com execução FP32.
Esses bytes excluem o ambiente instalado. Os antigos picos do notebook vinham
de baterias de extensões diferentes, inclusive outros idiomas; não substituem
esta comparação equivalente em português na placa.

`RESOURCE_BLOCKED` indica reprovação da verificação conservadora de memória
antes de uma nova carga: os carregadores padrão de Chatterbox e OmniVoice INT8
atingiram cerca de 7 GB no notebook. Não é uma medição ARM nem prova de que um
carregador otimizado seja inviável. A API OmniVoice antiga não estava mais
rodando após o reinício da placa e não foi recarregada por esse caminho.

As tentativas com uma thread são referências separadas e não entram nesta tabela.
A primeira tentativa do Supertonic falhou por resolução do symlink do Python;
o supervisor foi corrigido para preservar o ambiente virtual. O teste Pocket
com uma thread foi interrompido para atender ao pedido de paralelização.
As compilações preliminares do host C++ foram interrompidas para dar prioridade
às medições; o build incremental preserva os objetos já compilados.

Originais WAV em `audio/`; métricas brutas em `metrics/`; resumos em `summary/`.
Os áudios são preservados sem filtros nem normalização externa. A qualidade
perceptiva não foi pontuada automaticamente. Compilação não integra o tempo de
geração. Este benchmark mede processos residentes; não instala uma API nova.

O build C++ foi interrompido pelo limite de temperatura, antes de qualquer
inferência Ternary na placa. Os objetos compilados permanecem no diretório
`vendor/kitten-tts-2-cpp/build-arm/`; a próxima compilação é incremental. O
usuário só poderá restaurar a ventilação mais tarde. Nenhum processo pesado
de teste ficou ativo aguardando isso.

Regenerar este relatório: `python3 benchmarks/tts/scripts/report_arm.py`.
