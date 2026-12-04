# Jukebox — Benchmark de modelos TTS locais

## 1. Objetivo

Investigar, instalar, executar e comparar modelos de Text-to-Speech (TTS) para o projeto Jukebox, um assistente pessoal de voz executado em uma Orange Pi 4 Pro de 4 GB de RAM.

O objetivo não é simplesmente encontrar um modelo capaz de sintetizar texto, mas encontrar um modelo que produza uma voz natural, expressiva, dinâmica e adequada a uma conversa humana.

Nesta primeira etapa, todos os experimentos deverão ser realizados no notebook pessoal. A avaliação na Orange Pi será realizada posteriormente, após minha avaliação auditiva.

O OmniVoice apresentou excelente qualidade no notebook, mas, na Orange Pi, demorou aproximadamente 18 segundos para gerar apenas dois segundos de áudio, tornando sua utilização inviável na configuração testada.

## 2. Restrições

- Não utilizar o computador Artemis.
- Não executar experimentos na Orange Pi nesta etapa.
- Não utilizar APIs pagas ou serviços externos de síntese de voz.
- Toda inferência deverá acontecer localmente.
- Priorizar modelos pequenos, quantizados e otimizados para CPU ARM.
- Os modelos candidatos devem suportar português e inglês, mesmo que utilizem checkpoints específicos para cada idioma.
- Priorizar português brasileiro.
- Não modificar componentes existentes do projeto sem necessidade.
- Utilizar ambientes isolados para evitar conflitos de dependências.
- Utilizar `uv` para gerenciamento de ambientes Python sempre que possível.

## 3. Modelos que devem ser investigados

Investigue inicialmente os seguintes modelos:

| Modelo | Prioridade |
|---|---|
| Supertonic 3 | Muito alta |
| Pocket TTS Multilingual | Muito alta |
| Kitten TTS 2 Pico | Alta |
| Kitten TTS 2 Nano | Alta |
| Kitten TTS 2 Mini | Alta |
| Kitten TTS 2 Ternary | Alta |
| Kokoro 82M | Alta |
| Chatterbox Multilingual V3 | Média |
| OmniVoice 0.6B | Referência |
| Piper | Referência de eficiência |

Fontes iniciais:

- https://github.com/kyutai-labs/pocket-tts
- https://huggingface.co/kyutai/pocket-tts
- https://supertonic3.github.io/
- https://github.com/KittenML/KittenTTS
- https://huggingface.co/hexgrad/Kokoro-82M
- https://github.com/resemble-ai/chatterbox

Não se limite a essa lista. Pesquise outros modelos recentes que atendam aos requisitos, particularmente modelos que possuam:

- Menos de 200 milhões de parâmetros.
- Inferência otimizada para CPU.
- Implementações ONNX, GGML, Rust, C++ ou outras alternativas eficientes.
- Quantização INT8, INT4 ou inferior.
- Controle explícito de emoção.
- Controle de velocidade, pitch, pausas e intensidade.
- Eventos não verbais, como risadas, suspiros e respirações.
- Clonagem de voz.
- Geração de áudio em streaming.

Confirme as funcionalidades nas documentações oficiais. Não presuma que uma funcionalidade disponível em uma variante do modelo também esteja disponível nas demais.

Modelos que não suportem ambos os idiomas não deverão ser considerados candidatos principais.

## 4. Protocolo de geração

Todos os modelos deverão sintetizar exatamente os mesmos textos para permitir uma comparação auditiva justa.

Utilize uma voz masculina adulta, natural e conversacional, sempre que disponível.

Para modelos com múltiplas vozes, selecione inicialmente uma voz masculina adequada por idioma. Para modelos promissores, gere posteriormente exemplos com outras vozes disponíveis.

Mantenha a mesma identidade vocal ao testar diferentes emoções de um mesmo modelo.

Não altere os textos para favorecer um modelo específico, exceto pela inserção de marcadores emocionais oficialmente suportados.

### 4.1. Frase principal — Português brasileiro

Utilize a seguinte frase de exatamente 20 palavras:

"Hoje o dia está bonito, podemos preparar um café, colocar uma música tranquila e conversar sobre os nossos planos futuros."

### 4.2. Frase principal — Inglês

Utilize a seguinte frase de exatamente 20 palavras:

"Today is a beautiful day, we can make some coffee, play relaxing music, and talk about our plans for tomorrow."

### 4.3. Controle emocional isolado

Gere a mesma frase principal em português e inglês utilizando cada uma das seguintes condições, quando suportadas:

| ID | Condição | Comportamento esperado |
|---|---|---|
| E00 | Neutro | Conversação natural |
| E01 | Calmo | Fala suave, acolhedora e tranquila |
| E02 | Feliz | Entonação alegre e positiva |
| E03 | Empolgado | Energia elevada e entusiasmo |
| E04 | Triste | Voz contida e melancólica |
| E05 | Irritado | Entonação firme e impaciente |
| E06 | Ansioso | Fala tensa, ligeiramente acelerada |
| E07 | Surpreso | Mudanças perceptíveis de entonação |
| E08 | Sussurro | Voz sussurrada |
| E09 | Sonolento | Fala lenta e relaxada |
| E10 | Sarcástico | Entonação irônica |
| E11 | Sério | Fala firme e objetiva |

Não confunda velocidade reduzida com emoção de calma, nem velocidade elevada com felicidade.

Diferencie claramente os seguintes mecanismos:

- Controle emocional nativo.
- Controle por instrução textual.
- Controle por tags.
- Presets de estilo.
- Condicionamento por áudio de referência.
- Alteração de parâmetros de geração.
- Emoção inferida espontaneamente pelo conteúdo do texto.

Quando um modelo não suportar explicitamente determinada emoção, marque o teste como `UNSUPPORTED`. Não invente parâmetros ou instruções.

### 4.4. Cenários conversacionais realistas

Além da frase principal, utilize os seguintes cenários.

#### S01 — Acolhimento

PT-BR: "Ei, está tudo bem. Não precisa resolver tudo agora. Podemos conversar um pouco e pensar nisso com mais calma."

EN: "Hey, it's alright. You don't need to solve everything right now. We can talk and figure things out together."

Objetivo: avaliar suavidade, naturalidade e tom acolhedor.

#### S02 — Felicidade e entusiasmo

PT-BR: "Nossa, que notícia maravilhosa! Eu sabia que você conseguiria. Isso é incrível! Temos que comemorar essa conquista."

EN: "Wow, that's wonderful news! I knew you could do it. This is amazing! We really need to celebrate."

Objetivo: avaliar energia, variação melódica e espontaneidade.

#### S03 — Risada

PT-BR: "Não acredito que você fez isso! Essa foi muito boa. Agora eu realmente preciso ouvir o resto da história."

EN: "I can't believe you did that! That was hilarious. Now I really need to hear the rest of the story."

Insira uma risada natural após a primeira frase, utilizando o mecanismo oficial de cada modelo.

Objetivo: avaliar se a risada parece integrada à fala ou artificialmente inserida.

#### S04 — Suspiro e cansaço

PT-BR: "Ufa, finalmente terminamos. Foi um dia bem longo, mas pelo menos agora podemos descansar um pouco."

EN: "Phew, we're finally done. It was a pretty long day, but at least now we can get some rest."

Insira um suspiro antes da primeira frase quando houver suporte.

#### S05 — Sussurro

PT-BR: "Fala baixinho, viu? Acho que tem alguém dormindo no outro quarto. Não queremos acordar ninguém."

EN: "Keep your voice down, okay? I think someone is sleeping in the other room. We don't want to wake anyone."

Objetivo: verificar se o modelo consegue efetivamente sussurrar, e não apenas reduzir o volume.

#### S06 — Preocupação e urgência

PT-BR: "Espere um segundo! Acho que alguma coisa deu errado. Precisamos verificar o que aconteceu antes de continuar."

EN: "Wait a second! I think something went wrong. We need to check what happened before we continue."

Objetivo: avaliar mudanças de intensidade, ritmo e entonação.

#### S07 — Sarcasmo

PT-BR: "Ah, claro, porque obviamente o que faltava no meu dia era mais um problema para resolver. Que maravilha."

EN: "Oh, of course, because obviously what I needed today was another problem to solve. How wonderful."

Objetivo: avaliar ironia e interpretação pragmática.

#### S08 — Mudança emocional durante a fala

PT-BR: "Eu achei que tudo tinha dado errado. Mas espera... funcionou? Nossa, funcionou mesmo! Agora sim, conseguimos!"

EN: "I thought everything had gone wrong. But wait... it worked? Wow, it actually worked! We finally did it!"

A voz deverá começar preocupada, mudar para surpresa e terminar feliz e empolgada.

Priorize uma única geração quando o modelo suportar mudanças emocionais internas. Caso contrário, registre a limitação.

#### S09 — Hesitações e pausas

PT-BR: "Hum... deixa eu pensar. Ah, já sei! Talvez a gente possa tentar fazer isso de uma maneira diferente."

EN: "Hmm... let me think. Oh, I know! Maybe we could try doing this in a slightly different way."

Objetivo: avaliar pausas, hesitações e marcadores conversacionais.

#### S10 — Conversação cotidiana

PT-BR: "Opa, tudo bom? Claro, posso fazer isso para você. Vou colocar uma música tranquila enquanto a gente conversa."

EN: "Hey, how are you? Sure, I can do that for you. I'll play some relaxing music while we talk."

Objetivo: avaliar a adequação real ao comportamento esperado do Jukebox.

#### S11 — Respostas curtas

Gere áudios separados para cada expressão.

PT-BR:

- "Uhum."
- "Ah, entendi."
- "Sério?"
- "Peraí."
- "Nossa!"
- "Claro!"
- "Prontinho."
- "Pode deixar."
- "Tô te ouvindo."
- "Opa, tudo bom?"

EN:

- "Uh-huh."
- "Oh, I see."
- "Really?"
- "Wait."
- "Wow!"
- "Of course!"
- "All done."
- "Sure thing."
- "I'm listening."
- "Hey, how are you?"

Objetivo: avaliar naturalidade e latência em interações curtas.

#### S12 — Português e inglês na mesma fala

"Hoje eu vou testar o streaming de áudio do Jukebox. Se tudo funcionar, podemos dizer: everything is working perfectly."

Objetivo: verificar a capacidade de alternar idiomas sem perder a identidade vocal.

Este teste é complementar e não obrigatório para aprovação.

### 4.5. Eventos não verbais

Para os modelos que possuam suporte oficial, teste separadamente:

- Risada curta.
- Risada intensa.
- Suspiro.
- Respiração.
- Hesitação.
- Bocejo.
- Tosse.
- Sussurro.

Verifique quais eventos são realmente gerados e quais acabam sendo pronunciados literalmente pelo modelo.

### 4.6. Controles de geração

Quando suportado, realize testes variando individualmente:

- Velocidade: 0,85×, 1,0× e 1,15×.
- Intensidade emocional: baixa, média e alta.
- Pitch: baixo, padrão e alto.
- Duração das pausas.
- Temperatura.
- Parâmetros de expressividade.

Não realize o produto cartesiano de todas as configurações. Utilize uma configuração padrão e varie apenas um parâmetro por vez.

### 4.7. Clonagem de voz e condicionamento emocional

Para modelos como Pocket TTS e outros que suportem áudio de referência, investigue se diferentes estilos de uma mesma voz conseguem influenciar a geração.

Utilize referências autorizadas ou disponibilizadas com licença adequada para:

- Voz neutra.
- Voz calma.
- Voz feliz.
- Voz triste.
- Voz empolgada.
- Voz sussurrada.

Quando possível, utilize a mesma pessoa em todos os áudios de referência.

Caso não existam referências adequadas, documente a limitação. Não clone vozes de terceiros sem autorização.

Registre separadamente o custo de processamento da referência e o custo de síntese utilizando embeddings previamente calculados.

## 5. Benchmark computacional no notebook

Execute todos os modelos candidatos inicialmente em CPU.

Quando houver suporte à GPU, execute também uma configuração adicional utilizando CUDA. Não confunda desempenho em GPU com viabilidade na Orange Pi.

Para cada configuração, registre:

- Quantidade total de parâmetros.
- Tamanho dos pesos.
- Precisão e quantização.
- Runtime utilizado.
- Arquitetura e dispositivo de execução.
- Número de threads.
- Tempo de carregamento do modelo.
- Tempo até o primeiro trecho reproduzível de áudio.
- Tempo total de geração.
- Duração do áudio gerado.
- Real-Time Factor (RTF).
- Pico de RAM.
- Pico de VRAM, quando aplicável.
- Sample rate.
- Suporte a streaming nativo.

Calcule:

RTF = tempo de geração / duração do áudio.

Quanto menor o RTF, melhor.

Um RTF de 0,5 significa que cinco segundos de áudio são gerados em 2,5 segundos.

Meça separadamente:

- Cold start: modelo ainda não carregado.
- Warm start: modelo previamente carregado.
- Streaming: latência até o primeiro trecho de áudio.

Para a frase principal e as respostas curtas, realize um aquecimento seguido de pelo menos três execuções medidas.

Registre mediana, mínimo e máximo. Preserve as medições individuais.

Teste inicialmente a CPU com dois, quatro e oito threads, quando configurável.

Não extrapole diretamente os resultados do notebook para a Orange Pi.

## 6. Organização dos resultados

Crie uma estrutura semelhante a:

```text
benchmarks/tts/
├── README.md
├── configs/
├── scripts/
├── references/
├── audio/
│   ├── supertonic3/
│   │   ├── pt-br/
│   │   └── en/
│   ├── pocket-tts/
│   ├── kitten-tts/
│   ├── kokoro/
│   ├── chatterbox/
│   └── omnivoice/
├── metrics/
│   ├── runs.csv
│   ├── capabilities.csv
│   └── summary.csv
├── evaluation/
│   ├── index.html
│   ├── manifest.json
│   └── human_scores.csv
├── logs/
└── reports/
    └── benchmark_report.md
```

Adapte essa estrutura à organização já existente no projeto.

Utilize uma convenção consistente de nomes:

```text
{model}_{language}_{scenario}_{emotion}_{variant}.wav
```

Preserve os áudios originais gerados pelos modelos.

Não aplique redução de ruído, efeitos emocionais artificiais ou pós-processamento que possa mascarar a qualidade real.

Opcionalmente, produza cópias com volume normalizado para comparação auditiva, mantendo os originais disponíveis.

## 7. Interface de avaliação auditiva

Crie uma interface local para que eu possa escutar e avaliar todos os áudios diretamente no navegador.

Priorize uma interface simples em HTML, CSS e JavaScript ou utilize Streamlit caso seja mais adequado à estrutura do projeto.

A interface deverá permitir:

- Selecionar idioma.
- Selecionar cenário.
- Selecionar emoção.
- Comparar diferentes modelos lado a lado.
- Reproduzir e repetir os áudios.
- Visualizar o texto original.
- Consultar a configuração utilizada.
- Alternar entre avaliação identificada e avaliação cega.
- Randomizar a ordem dos modelos na avaliação cega.
- Registrar notas e comentários.
- Exportar avaliações para CSV ou JSON.

Na avaliação cega, não exiba nomes de modelos, métricas computacionais ou outras informações que possam influenciar minha percepção.

Permita comparar um mesmo cenário entre diferentes modelos sem precisar navegar individualmente pelas pastas.

## 8. Critérios de avaliação humana

Utilize notas de 1 a 5 para:

| Critério | Peso |
|---|---:|
| Naturalidade da voz | 25% |
| Expressividade emocional | 25% |
| Qualidade do português brasileiro | 20% |
| Fluidez conversacional | 15% |
| Qualidade do inglês | 10% |
| Consistência da identidade vocal | 5% |

Permita avaliações adicionais para:

- Qualidade das risadas.
- Naturalidade das pausas.
- Qualidade dos sussurros.
- Mudanças emocionais dentro de uma fala.
- Pronúncia.
- Artefatos sonoros.
- Preferência pessoal pela voz.

Não atribua notas subjetivas em meu nome.

As métricas computacionais devem ser apresentadas separadamente da avaliação auditiva.

## 9. Critérios para a futura execução na Orange Pi

Para cada modelo, investigue documentalmente:

- Compatibilidade com Linux ARM64.
- Disponibilidade de runtimes nativos.
- Possibilidade de quantização.
- Dependências de CUDA.
- Consumo potencial de memória.
- Possibilidade de pré-carregamento.
- Possibilidade de descarregamento seletivo.
- Compatibilidade com geração em streaming.
- Possibilidade de utilização da NPU Allwinner A733.

Não execute testes na Orange Pi nesta etapa.

Classifique a viabilidade como:

- Alta.
- Moderada.
- Baixa.
- Desconhecida.

Justifique a classificação com evidências e diferencie resultados medidos de estimativas.

A meta futura é conseguir RTF inferior a 1 na Orange Pi, preferencialmente inferior a 0,5, com baixa latência até o primeiro áudio.

## 10. Estratégia de execução

Inspecione inicialmente o projeto existente e identifique o ambiente e as configurações disponíveis.

Em seguida:

1. Investigue os modelos e suas funcionalidades.
2. Instale os modelos em ambientes isolados.
3. Implemente adaptadores reutilizáveis para cada modelo.
4. Execute testes mínimos de funcionamento.
5. Gere todos os cenários compatíveis.
6. Execute os benchmarks computacionais.
7. Organize os áudios e as métricas.
8. Implemente a interface de avaliação.
9. Valide a reprodução de todos os arquivos.
10. Produza o relatório final.

Caso utilize agentes paralelos, distribua a investigação e a implementação dos adaptadores entre eles. Não execute benchmarks computacionais simultaneamente, pois isso comprometeria as medições.

Não abandone todo o experimento caso um modelo apresente dificuldades de instalação. Registre o erro, tente alternativas razoáveis e continue com os demais.

Utilize os seguintes estados:

- `PASS`
- `FAIL`
- `UNSUPPORTED`
- `BLOCKED`
- `NOT_TESTED`

Não invente resultados nem funcionalidades.

## 11. Entregáveis

Ao finalizar, disponibilize:

- Todos os arquivos de áudio gerados.
- Scripts reproduzíveis de instalação e execução.
- Configurações utilizadas.
- Métricas individuais e consolidadas.
- Matriz de funcionalidades.
- Interface local de avaliação auditiva.
- Relatório com resultados, limitações e recomendações técnicas.
- Comando para iniciar a interface.
- Lista de candidatos para a futura etapa na Orange Pi.

Não selecione definitivamente o modelo vencedor antes da minha avaliação auditiva.

Execute efetivamente os experimentos. Não se limite a produzir um planejamento ou sugestões de implementação.

A etapa seguinte será definida somente depois que eu escutar os áudios e identificar quais modelos possuem a qualidade vocal que desejo para o Jukebox.