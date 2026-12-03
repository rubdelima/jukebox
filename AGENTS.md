# Jukebokx

Para gerar voz, consultar ou controlar o modelo, leia
[skills/jukebokx-voice/SKILL.md](skills/jukebokx-voice/SKILL.md).
Ela define o contrato real da API e o fluxo de áudio em memória.

O usuário quer ouvir áudio temporário sem salvá-lo. Preserve esse comportamento
na API e no notebook, inclusive ao salvar saídas e estado dos widgets.
Os pesos do modelo têm cache separado. Para configuração e execução, veja README.md.

Validação local: `.venv/bin/python -m pytest -q`. Esses testes usam um modelo simulado;
uma medida de GPU ou qualidade de voz requer inferência real, identificada como tal.

<!-- CODEGRAPH_START -->
## CodeGraph

Se existir `.codegraph/` na raiz, consulte `codegraph_explore` ou
`codegraph explore "<pergunta>"` antes de grep/find ou leitura de código para localizar
ou entender símbolos. Sem `.codegraph/`, não indexe por iniciativa própria.
<!-- CODEGRAPH_END -->
