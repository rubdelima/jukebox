# Speaker attributes and spoken-text syntax

These are model controls, not arbitrary prose prompts. The CLI validates English attributes;
the native upstream model also has Chinese attribute spellings and dialects. See the
[pinned upstream attribute documentation](https://github.com/k2-fsa/OmniVoice/blob/4d5ed0f0621507e8aebd4560bde316549e85c553/docs/voice-design.md)
and the installed `omnivoice/utils/voice_design.py` for those native spellings.

## `instruct`: speaker description

Choose zero or one entry from each row, then separate selected entries with commas.

| Category | Exact English values |
| --- | --- |
| Gender | `male`, `female` |
| Age | `child`, `teenager`, `young adult`, `middle-aged`, `elderly` |
| Pitch | `very low pitch`, `low pitch`, `moderate pitch`, `high pitch`, `very high pitch` |
| Style | `whisper` |
| English accent | `american accent`, `british accent`, `australian accent`, `canadian accent`, `indian accent`, `chinese accent`, `korean accent`, `japanese accent`, `portuguese accent`, `russian accent` |

Accent attributes only control English speech. In particular, `portuguese accent` does not
mean a Brazilian Portuguese voice; do not add it to Portuguese speech to promise that result.
Voice Design was trained on English and Chinese; evaluate Portuguese results by listening.

Examples:

```bash
uv run voice-online "Boa noite. Vamos começar." --instruct "female, young adult, low pitch"
uv run voice-online "Vou falar mais baixo." --instruct "male, low pitch, whisper"
uv run voice-online "Hello, welcome back." --language en --instruct "female, british accent"
```

Invalid combinations include `male, female` or `low pitch, high pitch`. `happy`, `angry`,
`sad`, and `Brazilian accent` are not supported attributes in this version. Do not invent an
emotion argument or translate tags. Omitting attributes lets the model fill the gaps; it is
not a named preset. The Portuguese wrapper now reuses a generated reference in RAM for the
same attributes/seed; native Voice Design does not guarantee the same speaker every time.

## `text`: recognized non-verbal tags

Place these exact, lowercase bracketed tokens in the text to be spoken:

| Tags | Vocalization family |
| --- | --- |
| `[laughter]` | Laughter |
| `[sigh]` | Sigh |
| `[confirmation-en]` | Confirmation vocalization |
| `[question-en]`, `[question-ah]`, `[question-oh]`, `[question-ei]`, `[question-yi]` | Questioning vocalizations |
| `[surprise-ah]`, `[surprise-oh]`, `[surprise-wa]`, `[surprise-yo]` | Surprise vocalizations |
| `[dissatisfaction-hnn]` | Dissatisfaction vocalization |

The suffixes are parts of token names, not request language settings. This is the complete
non-verbal list in the pinned `_NONVERBAL_PATTERN` implementation. See the
[official text-control examples](https://github.com/k2-fsa/OmniVoice/blob/4d5ed0f0621507e8aebd4560bde316549e85c553/README.md#non-verbal--pronunciation-control).
No `[whisper]`, `[laugh]`, `[laugth]`, `[cry]`, or `[pause]` tag is defined there. A pause
length is not controlled by inventing `[pause=1]`. Use ordinary punctuation for phrasing.

```bash
uv run voice-online "[laughter] Essa foi boa. Vamos tentar de novo?" --instruct "female, young adult"
uv run voice-online "[sigh] Tudo bem. Vou tentar novamente." --instruct "male, low pitch"
uv run voice-online "[surprise-oh] Você já terminou?" --instruct "female"
```

A supported tag is not a guarantee of a specific audible result. Test one change at a time;
avoid a large number of tags in one sentence. Keep tags in `text`, not in `instruct`.

## Pronunciation and numbers

English pronunciation overrides use uppercase CMU phonemes in brackets, including stress
digits, for example `"He plays the [B EY1 S] guitar."`. The CLI preserves that syntax. It
checks the bracket form but does not verify each phoneme against a pronunciation dictionary.
Do not claim that English phoneme controls are a Portuguese pronunciation system.

Native Chinese input supports uppercase pinyin syllables with tone digits (1–5), embedded
in the text. Use it only for Chinese pronunciation; consult the upstream examples rather
than guessing a transliteration for Portuguese.

For Portuguese numbers and abbreviations, writing the intended spoken form directly is the
simplest supported approach: `"vinte e três reais"` rather than relying on ambiguous symbols.
The upstream optional `normalize_text` feature requires additional text-normalization
packages; it is not exposed by this CLI/API. Do not send it as an API field.

## Working English parameter names

```bash
uv run voice-online "Olá!" --language pt --instruct "female, low pitch" --speed 0.9 --num-step 32
```

`--speed 0.9` is slower than 1.0; `1.2` is faster. `--num-step 16` uses fewer generation
iterations than 32. Those numbers are actual inputs, not a qualitative preset. Text, tags,
and instruct can change every request. Quantization and dtype require model initialization.
