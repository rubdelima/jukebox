# Benchmark local de vozes

A tela inicial contém somente **10 áudios em português, cerca de 84 segundos no total**. Abra `python3 benchmarks/tts/scripts/serve.py` e acesse http://127.0.0.1:8877. Marque as vozes que quiser explorar. A bateria extensa está interrompida; medições e originais já produzidos continuam preservados. A avaliação técnica completa fica no link avançado.

A seleção inicial e suas métricas rodam no notebook. A etapa posterior, autorizada pelo usuário, mede os selecionados na Orange Pi e preserva os resultados separadamente em `arm/`. Os áudios WAV originais ficam em `audio/` para comparação; os pesos ficam separados em `models/`. A avaliação de naturalidade, sotaque, identidade e emoções pertence ao ouvinte.

Os 10 candidatos são Supertonic 3, Pocket TTS Multilingual, Kitten 2 Pico/Nano/Mini/Ternary, Kokoro 82M int8, Piper medium, Chatterbox Multilingual V3 e OmniVoice. `pocket24l` é a variante adicional com português de 24 camadas; inglês permanece no checkpoint padrão. Temperaturas e int8 do Pocket são configurações distintas.

As variantes `omnivoice-int8`, `pocket-int8` e `kitten-2-ternary-cpp` mantêm os baselines separados. OmniVoice int8 aplica o helper local apenas no transformer, com codec FP32; Pocket int8 usa o controle nativo, com atenção/FFN quantizados. Os arquivos originais continuam iguais. `research/cpu_variants.json` declara o escopo de cada variante.

## Preparação

### Orange Pi (Linux ARM64)

Com os pesos dos manifestos ARM já transferidos para `models/`, prepare os ambientes CPU:

```bash
bash benchmarks/tts/scripts/setup_arm_small.sh --only all
bash benchmarks/tts/scripts/setup_arm_kitten.sh mini
bash benchmarks/tts/scripts/setup_arm_kitten.sh cpp
```

Uma frase em português, um aquecimento e três inferências no mesmo processo, com oito threads e acesso aos oito núcleos:

```bash
benchmarks/tts/envs/arm-supertonic3/bin/python benchmarks/tts/scripts/benchmark_arm.py \
  --config benchmarks/tts/configs/arm/supertonic3.json \
  --threads 8 --cpus 0,1,2,3,4,5,6,7 --max-temp 90 --timeout 600
```

Troque a configuração por `kitten-2-mini.json` ou `pocket.json`. Para o host nativo, compile com `benchmarks/tts/envs/arm-supertonic3/bin/python benchmarks/tts/scripts/build_arm_guarded.py --jobs 2` e use `kitten-2-ternary-cpp.json` com dois aquecimentos. A compilação usa a mesma trava de inferência para não disputar CPU com as medições.

Os JSONs em `arm/summary/` separam carga, inferência medida, pico de RSS durante inferência, pico total, swap e temperatura. As tentativas com uma thread são referências separadas; não representam o desempenho paralelo. O monitor encerra apenas o processo de teste quando atinge o limite configurado. Na configuração observada da placa, os pontos passivos do kernel são 70/90 °C e o crítico é 110 °C. Isso não garante ausência de redução de frequência: consulte o CSV de cada execução. A NPU não participa destes testes.

OmniVoice INT8 e Chatterbox V3 exigem a verificação `arm_reference_preflight.py` antes de uma carga nova. O pico observado dos carregadores padrão no notebook excedeu a RAM física desta placa de 4 GB; uma reprovação dessa verificação não é uma medição de inferência na Orange Pi.

### Notebook

Na raiz do repositório, com `uv` instalado:

```bash
bash benchmarks/tts/scripts/setup_supertonic_pocket.sh
bash benchmarks/tts/scripts/setup_small_models.sh
bash benchmarks/tts/scripts/setup_kitten_ternary.sh
bash benchmarks/tts/scripts/setup_chatterbox.sh
```

Os scripts criam ambientes isolados e baixam os arquivos fixados em revisões oficiais. Eles consomem vários GB; consulte `research/` e os manifestos antes de repetir downloads. OmniVoice reutiliza o ambiente `.venv` do projeto e os pesos já preparados. Chatterbox/OmniVoice usam uma referência sintética fixa declarada nas configurações; confira o caminho e a proveniência em `configs/models/` antes de reproduzir em outra máquina. Os caminhos absolutos nas configurações representam esta instalação e devem ser ajustados ao mover a pasta.

GPU NVIDIA, como configuração adicional:

```bash
bash benchmarks/tts/scripts/setup_pocket_cuda.sh
```

Esse ambiente CUDA pertence ao notebook. Na Orange Pi, o caminho documental é Linux ARM64 CPU; o índice CUDA não serve para A733. A NPU não está integrada aos adaptadores atuais.

Kitten Ternary C++, com o ambiente CPU `small-onnx` já preparado:

```bash
bash benchmarks/tts/scripts/build_kitten_cpp.sh
```

O script usa o compilador C++20 e CMake já instalados, CPU LibTorch do ambiente, fontes fixadas do fork oficial e pesos TQ2_1 GGUF/student_w4. Não instala pacotes do sistema. Ele compila o CLI e o host JSONL residente; não o execute junto com medições. Outra máquina precisa fornecer um compilador e dependências compatíveis. A configuração `kitten-2-ternary-cpp` exige dois aquecimentos antes das repetições medidas; a carga do host ocorre uma vez por worker. Não há streaming nem evidência de kernel TQ2_1 otimizado para NEON.

## Gerar os testes

Comece pelo teste curto de português e inglês de um modelo:

```bash
python3 benchmarks/tts/scripts/run.py --models supertonic3 --phases smoke
```

O coordenador inicia o Python correto de cada configuração e executa os modelos em sequência. Depois, para os candidatos desejados:

```bash
python3 benchmarks/tts/scripts/run.py --models supertonic3 pocket pocket24l kitten-2-pico kitten-2-nano kitten-2-mini kitten-2-ternary kokoro piper chatterbox-v3 omnivoice --threads 2 4 8 --phases timing scenarios
```

`timing` faz aquecimento e repetições; `scenarios` gera os cenários e controles nativos declarados. Controles indisponíveis recebem `UNSUPPORTED`, sem imitação por efeitos. A pausa do Supertonic é um intervalo entre blocos do próprio SDK; não altera uma frase que gere apenas um bloco. Não execute dois coordenadores ao mesmo tempo: a disputa por CPU/GPU invalida a comparação.

Pocket na GPU, em rodada separada:

```bash
python3 benchmarks/tts/scripts/run.py --models pocket-cuda --device cuda:0 --threads 4 --phases smoke timing scenarios
```

Os parâmetros de inicialização usam arquivos separados, por exemplo `pocket-int8`, `pocket-temp-04`, `pocket-temp-07` e `pocket-temp-10`. A temperatura controla amostragem; não representa uma emoção. A API GPU do Pocket é experimental conforme a documentação oficial.

Para medir as variantes CPU explicitamente:

```bash
python3 benchmarks/tts/scripts/run.py --models omnivoice-int8 pocket-int8 kitten-2-ternary-cpp --threads 2 4 8 --phases timing scenarios
```

## Escutar e avaliar

```bash
python3 benchmarks/tts/scripts/collect.py
python3 benchmarks/tts/scripts/serve.py
```

Abra **http://127.0.0.1:8877** no navegador. A página oferece comparação dos áudios disponíveis e avaliação humana. Use `Ctrl+C` no terminal para encerrar o servidor. Os resultados brutos ficam em `metrics/runs.csv`, as estatísticas em `metrics/summary.csv`, o catálogo em `evaluation/manifest.json` e os logs em `logs/`.

Os áudios gerados são ignorados pelo Git e preservados localmente para escuta e comparação. Não desaparecerão ao fechar a página; remover arquivos locais invalida os respectivos links da avaliação. Os manifestos e métricas registram qual saída foi usada.

## Capacidades e ARM

```bash
python3 benchmarks/tts/scripts/capabilities.py
```

Este comando usa apenas as pesquisas JSON e não carrega modelos. Ele regenera `metrics/capabilities.csv` e `reports/arm_feasibility.md`, com links das fontes, parâmetros publicados versus contagens exatas disponíveis, divisão dos arquivos principais/auxiliares e quantização explícita. Sua classificação documental de viabilidade ARM não substitui medições. Nenhum tempo ou pico de RAM da Orange Pi é projetado a partir do notebook.

Os estados são `PASS`, `FAIL`, `UNSUPPORTED`, `BLOCKED` e `NOT_TESTED`. Um `PASS` documental significa que a fonte confirma a capacidade; não atribui qualidade perceptiva. Campos desconhecidos permanecem vazios. Consulte as licenças por modelo/voz em `research/`, especialmente os limites não comerciais de certos pesos e vozes.

## Preparação portátil ARM: Supertonic e Pocket

Somente depois de atualizar o repositório na placa, copie os pesos já presentes no notebook, mantendo os caminhos relativos de `configs/arm-supertonic-pocket-assets.json`. São 10 arquivos, **624.173.312 bytes**, para Supertonic M1 e Pocket português 6l/Rafael. O arquivo registra hashes e revisões; inglês e Pocket 24l não são necessários para a rodada de 20 palavras em português. Nenhum script desta preparação baixa pesos novamente.

Na raiz do repositório da máquina ARM:

```bash
bash benchmarks/tts/scripts/setup_arm_small.sh --model-dir "$PWD/benchmarks/tts/models"
```

Use `--only supertonic3` ou `--only pocket` para preparar apenas um runtime. `--model-dir` é a raiz que contém `supertonic3/` e `pocket/`; ela pode ficar em outro disco. O script instala Python 3.12 com `uv`, cria ambientes separados e usa requisitos CPU específicos em `configs/arm-*-requirements.txt`, sem aplicar o freeze x86/CUDA do notebook ou os grupos padrão de `uv sync`. Ele exige Linux ARM64 e glibc ≥2.28; o índice oficial PyTorch CPU fornece Torch 2.8 para esta plataforma. Nenhum pacote do sistema é instalado.

O helper `setup_arm_small.py` valida tamanho/SHA256 dos arquivos transferidos e gera `configs/arm/supertonic3.json` e `configs/arm/pocket.json` com os caminhos **da máquina atual**. O YAML do Pocket é recriado a partir do pacote oficial 4.0.1, apontando apenas aos arquivos locais, com somente português carregado. Estes scripts preparam ambiente/configuração; não carregam modelos, iniciam API nem executam inferências. A execução remota e a parada de um servidor antigo pertencem à coordenação da rodada.
