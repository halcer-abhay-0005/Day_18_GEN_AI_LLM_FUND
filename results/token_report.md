# Task A — token inspection

Model under test: `qwen3:8b` (Ollama). Tokenizer: Qwen3 byte-level BPE with **151,669 ids**, loaded from the official `tokenizer.json`. The model's embedding matrix has 151,936 rows; the extra 267 rows are unused padding.

Reference tokenizers: `cl100k_base` (GPT-4) and `o200k_base` (GPT-4o), via `tiktoken`. They are here to show that the count is a property of the vocabulary, not of the text.

## Counts for varied inputs

| sample | chars | bytes | words | qwen3 | cl100k | o200k | chars/token | tokens/word | chars÷4 estimate | estimate error |
|---|---|---|---|---|---|---|---|---|---|---|
| english-prose | 134 | 134 | 24 | **28** | 28 | 28 | 4.79 | 1.17 | 34 | +21% |
| english-policy | 165 | 165 | 25 | **37** | 35 | 33 | 4.46 | 1.48 | 41 | +11% |
| python-code | 184 | 184 | 28 | **54** | 53 | 53 | 3.41 | 1.93 | 46 | -15% |
| json-payload | 89 | 89 | 9 | **33** | 31 | 32 | 2.70 | 3.67 | 22 | -33% |
| hindi-devanagari | 59 | 161 | 9 | **54** | 60 | 22 | 1.09 | 6.00 | 15 | -72% |
| chinese | 22 | 66 | 1 | **14** | 23 | 16 | 1.57 | 14.00 | 6 | -57% |
| emoji | 47 | 57 | 9 | **15** | 16 | 12 | 3.13 | 1.67 | 12 | -20% |
| url-uuid | 87 | 87 | 1 | **46** | 42 | 42 | 1.89 | 46.00 | 22 | -52% |
| numbers-dates | 58 | 58 | 9 | **43** | 30 | 30 | 1.35 | 4.78 | 14 | -67% |
| whitespace | 19 | 19 | 5 | **9** | 9 | 9 | 2.11 | 1.80 | 5 | -44% |
| mixed-script | 81 | 111 | 16 | **40** | 42 | 29 | 2.02 | 2.50 | 20 | -50% |
| rare-words | 104 | 104 | 3 | **30** | 30 | 28 | 3.47 | 10.00 | 26 | -13% |

![Token counts by tokenizer](token_counts.png)

## Why characters and tokens differ

The tokenizer is a **byte-level BPE**: the input is first turned into UTF-8 bytes, then frequent byte sequences are merged into single tokens. Consequences visible in the table:

- English averages roughly one token per 4 characters, because common words and word fragments are single tokens. The `chars÷4` rule of thumb is decent here and badly wrong elsewhere.
- Devanagari and Chinese are expensive per character: a 3-byte code point can be split across several tokens, so a short sentence costs 20-40 tokens. Token budgets must be set per language.
- Code and JSON are cheap per character but not per *line*: indentation and punctuation are their own tokens, which is why code burns context faster than prose of the same length.
- Numbers and UUIDs fragment into short digit groups; the model sees `8f14e45f` as several pieces, not as one identifier.
- One emoji is one character but up to 4 bytes; in this vocabulary it is usually 1-2 tokens.

### Token-by-token view

**english-policy** — 37 tokens for 165 characters (165 bytes)

| # | id | piece | rendered |
|---|---|---|---|
| 1 | 44845 | `Customers` | `Customers` |
| 2 | 1231 | `Ġmay` | `␣may` |
| 3 | 1681 | `Ġrequest` | `␣request` |
| 4 | 264 | `Ġa` | `␣a` |
| 5 | 20965 | `Ġrefund` | `␣refund` |
| 6 | 2878 | `Ġwithin` | `␣within` |
| 7 | 220 | `Ġ` | `␣` |
| 8 | 19 | `4` | `4` |
| 9 | 20 | `5` | `5` |
| 10 | 2849 | `Ġdays` | `␣days` |
| 11 | 315 | `Ġof` | `␣of` |
| 12 | 7627 | `Ġpurchase` | `␣purchase` |
| 13 | 13 | `.` | `.` |
| 14 | 362 | `ĠA` | `␣A` |
| 15 | 220 | `Ġ` | `␣` |
| 16 | 16 | `1` | `1` |
| 17 | 17 | `2` | `2` |
| 18 | 4 | `%` | `%` |
| 19 | 2732 | `Ġrest` | `␣rest` |
| 20 | 70091 | `ocking` | `ocking` |
| 21 | 11060 | `Ġfee` | `␣fee` |
| 22 | 16790 | `Ġapplies` | `␣applies` |
| 23 | 311 | `Ġto` | `␣to` |
| 24 | 8930 | `Ġopened` | `␣opened` |
| 25 | 11773 | `Ġhardware` | `␣hardware` |
| 26 | 11 | `,` | `,` |
| 27 | 323 | `Ġand` | `␣and` |
| 28 | 7377 | `Ġdigital` | `␣digital` |
| 29 | 91984 | `Ġlicences` | `␣licences` |
| 30 | 525 | `Ġare` | `␣are` |
| 31 | 2477 | `Ġnon` | `␣non` |
| 32 | 43007 | `-ref` | `-ref` |
| 33 | 1241 | `und` | `und` |
| 34 | 480 | `able` | `able` |
| 35 | 1283 | `Ġafter` | `␣after` |
| 36 | 15099 | `Ġactivation` | `␣activation` |
| 37 | 13 | `.` | `.` |

**python-code** — 54 tokens for 184 characters (184 bytes)

| # | id | piece | rendered |
|---|---|---|---|
| 1 | 750 | `def` | `def` |
| 2 | 20965 | `Ġrefund` | `␣refund` |
| 3 | 10784 | `_total` | `_total` |
| 4 | 33989 | `(amount` | `(amount` |
| 5 | 25 | `:` | `:` |
| 6 | 2224 | `Ġfloat` | `␣float` |
| 7 | 11 | `,` | `,` |
| 8 | 8930 | `Ġopened` | `␣opened` |
| 9 | 25 | `:` | `:` |
| 10 | 1807 | `Ġbool` | `␣bool` |
| 11 | 8 | `)` | `)` |
| 12 | 1464 | `Ġ->` | `␣->` |
| 13 | 2224 | `Ġfloat` | `␣float` |
| 14 | 510 | `:Ċ` | `:\n` |
| 15 | 262 | `ĠĠĠ` | `␣␣␣` |
| 16 | 4210 | `Ġ"""` | `␣"""` |
| 17 | 5598 | `Return` | `Return` |
| 18 | 279 | `Ġthe` | `␣the` |
| 19 | 20965 | `Ġrefund` | `␣refund` |
| 20 | 1283 | `Ġafter` | `␣after` |
| 21 | 279 | `Ġthe` | `␣the` |
| 22 | 2732 | `Ġrest` | `␣rest` |
| 23 | 70091 | `ocking` | `ocking` |
| 24 | 11060 | `Ġfee` | `␣fee` |
| 25 | 14442 | `."""Ċ` | `."""\n` |
| 26 | 262 | `ĠĠĠ` | `␣␣␣` |
| 27 | 11060 | `Ġfee` | `␣fee` |
| 28 | 284 | `Ġ=` | `␣=` |
| 29 | 220 | `Ġ` | `␣` |
| 30 | 15 | `0` | `0` |
| 31 | 13 | `.` | `.` |
| 32 | 16 | `1` | `1` |
| 33 | 17 | `2` | `2` |
| 34 | 421 | `Ġif` | `␣if` |
| 35 | 8930 | `Ġopened` | `␣opened` |
| 36 | 770 | `Ġelse` | `␣else` |
| 37 | 220 | `Ġ` | `␣` |
| 38 | 15 | `0` | `0` |
| 39 | 13 | `.` | `.` |
| 40 | 15 | `0` | `0` |
| 41 | 198 | `Ċ` | `\n` |
| 42 | 262 | `ĠĠĠ` | `␣␣␣` |
| 43 | 470 | `Ġreturn` | `␣return` |
| 44 | 4778 | `Ġround` | `␣round` |
| 45 | 33989 | `(amount` | `(amount` |
| 46 | 353 | `Ġ*` | `␣*` |
| 47 | 320 | `Ġ(` | `␣(` |
| 48 | 16 | `1` | `1` |
| 49 | 481 | `Ġ-` | `␣-` |
| 50 | 11060 | `Ġfee` | `␣fee` |
| 51 | 701 | `),` | `),` |
| 52 | 220 | `Ġ` | `␣` |
| 53 | 17 | `2` | `2` |
| 54 | 340 | `)Ċ` | `)\n` |

**hindi-devanagari** — 54 tokens for 59 characters (161 bytes)

| # | id | piece | rendered |
|---|---|---|---|
| 1 | 64704 | `à¤ķ` | `क` |
| 2 | 12619 | `à¥` | `⟨e0 a5⟩` |
| 3 | 225 | `ĥ` | `⟨83⟩` |
| 4 | 86162 | `à¤ª` | `प` |
| 5 | 145420 | `à¤¯` | `य` |
| 6 | 23868 | `à¤¾` | `ा` |
| 7 | 91217 | `Ġà¤®` | `␣म` |
| 8 | 34370 | `à¥ĩ` | `े` |
| 9 | 44179 | `à¤°` | `र` |
| 10 | 23868 | `à¤¾` | `ा` |
| 11 | 14925 | `Ġà¤` | `⟨20 e0 a4⟩` |
| 12 | 108 | `°` | `⟨b0⟩` |
| 13 | 42311 | `à¤¿à¤` | `⟨e0 a4 bf e0 a4⟩` |
| 14 | 104 | `«` | `⟨ab⟩` |
| 15 | 72314 | `à¤Ĥ` | `ं` |
| 16 | 146187 | `à¤¡` | `ड` |
| 17 | 14925 | `Ġà¤` | `⟨20 e0 a4⟩` |
| 18 | 97 | `¤` | `⟨a4⟩` |
| 19 | 43647 | `à¥Ģ` | `ी` |
| 20 | 60096 | `à¤¨` | `न` |
| 21 | 47809 | `Ġà¤ķ` | `␣क` |
| 22 | 31411 | `à¤¾à¤` | `⟨e0 a4 be e0 a4⟩` |
| 23 | 108 | `°` | `⟨b0⟩` |
| 24 | 30484 | `à¥įà¤` | `⟨e0 a5 8d e0 a4⟩` |
| 25 | 107 | `¯` | `⟨af⟩` |
| 26 | 145256 | `à¤¦` | `द` |
| 27 | 42311 | `à¤¿à¤` | `⟨e0 a4 bf e0 a4⟩` |
| 28 | 113 | `µ` | `⟨b5⟩` |
| 29 | 78368 | `à¤¸` | `स` |
| 30 | 54575 | `à¥ĭ` | `ो` |
| 31 | 72314 | `à¤Ĥ` | `ं` |
| 32 | 91217 | `Ġà¤®` | `␣म` |
| 33 | 54784 | `à¥ĩà¤` | `⟨e0 a5 87 e0 a4⟩` |
| 34 | 224 | `Ĥ` | `⟨82⟩` |
| 35 | 83636 | `Ġà¤ª` | `␣प` |
| 36 | 85033 | `à¥įà¤°` | `्र` |
| 37 | 54575 | `à¥ĭ` | `ो` |
| 38 | 78368 | `à¤¸` | `स` |
| 39 | 54784 | `à¥ĩà¤` | `⟨e0 a5 87 e0 a4⟩` |
| 40 | 116 | `¸` | `⟨b8⟩` |
| 41 | 47809 | `Ġà¤ķ` | `␣क` |
| 42 | 44179 | `à¤°` | `र` |
| 43 | 54784 | `à¥ĩà¤` | `⟨e0 a5 87 e0 a4⟩` |
| 44 | 224 | `Ĥ` | `⟨82⟩` |
| 45 | 146031 | `à¥¤` | `।` |
| 46 | 14925 | `Ġà¤` | `⟨20 e0 a4⟩` |
| 47 | 100 | `§` | `⟨a7⟩` |
| 48 | 60096 | `à¤¨` | `न` |
| 49 | 30484 | `à¥įà¤` | `⟨e0 a5 8d e0 a4⟩` |
| 50 | 107 | `¯` | `⟨af⟩` |
| 51 | 145535 | `à¤µ` | `व` |
| 52 | 31411 | `à¤¾à¤` | `⟨e0 a4 be e0 a4⟩` |
| 53 | 99 | `¦` | `⟨a6⟩` |
| 54 | 146031 | `à¥¤` | `।` |

**emoji** — 15 tokens for 47 characters (57 bytes)

| # | id | piece | rendered |
|---|---|---|---|
| 1 | 3945 | `Ref` | `Ref` |
| 2 | 1241 | `und` | `und` |
| 3 | 11792 | `Ġapproved` | `␣approved` |
| 4 | 25521 | `Ġâľ` | `⟨20 e2 9c⟩` |
| 5 | 227 | `ħ` | `⟨85⟩` |
| 6 | 11162 | `ĠðŁ` | `⟨20 f0 9f⟩` |
| 7 | 236 | `İ` | `⟨8e⟩` |
| 8 | 231 | `ī` | `⟨89⟩` |
| 9 | 145080 | `ðŁĻĤ` | `🙂` |
| 10 | 1959 | `ĠâĢĶ` | `␣—` |
| 11 | 4486 | `Ġplease` | `␣please` |
| 12 | 1779 | `Ġcheck` | `␣check` |
| 13 | 697 | `Ġyour` | `␣your` |
| 14 | 22883 | `Ġinbox` | `␣inbox` |
| 15 | 13 | `.` | `.` |

**numbers-dates** — 43 tokens for 58 characters (58 bytes)

| # | id | piece | rendered |
|---|---|---|---|
| 1 | 4431 | `Order` | `Order` |
| 2 | 220 | `Ġ` | `␣` |
| 3 | 23 | `8` | `8` |
| 4 | 23 | `8` | `8` |
| 5 | 16 | `1` | `1` |
| 6 | 17 | `2` | `2` |
| 7 | 2790 | `Ġtotal` | `␣total` |
| 8 | 19215 | `ĠRs` | `␣Rs` |
| 9 | 220 | `Ġ` | `␣` |
| 10 | 16 | `1` | `1` |
| 11 | 11 | `,` | `,` |
| 12 | 17 | `2` | `2` |
| 13 | 19 | `4` | `4` |
| 14 | 11 | `,` | `,` |
| 15 | 24 | `9` | `9` |
| 16 | 24 | `9` | `9` |
| 17 | 24 | `9` | `9` |
| 18 | 13 | `.` | `.` |
| 19 | 20 | `5` | `5` |
| 20 | 15 | `0` | `0` |
| 21 | 389 | `Ġon` | `␣on` |
| 22 | 220 | `Ġ` | `␣` |
| 23 | 17 | `2` | `2` |
| 24 | 15 | `0` | `0` |
| 25 | 17 | `2` | `2` |
| 26 | 21 | `6` | `6` |
| 27 | 12 | `-` | `-` |
| 28 | 16 | `1` | `1` |
| 29 | 16 | `1` | `1` |
| 30 | 12 | `-` | `-` |
| 31 | 18 | `3` | `3` |
| 32 | 15 | `0` | `0` |
| 33 | 518 | `Ġat` | `␣at` |
| 34 | 220 | `Ġ` | `␣` |
| 35 | 16 | `1` | `1` |
| 36 | 19 | `4` | `4` |
| 37 | 25 | `:` | `:` |
| 38 | 15 | `0` | `0` |
| 39 | 20 | `5` | `5` |
| 40 | 25 | `:` | `:` |
| 41 | 15 | `0` | `0` |
| 42 | 22 | `7` | `7` |
| 43 | 13 | `.` | `.` |

### Why `strawberry` is hard

The word is tokenized as `str` + `aw` + `berry` (3 tokens). The model never sees individual letters; it sees three opaque ids. Counting the letter `r` therefore requires the model to have learned a spelling procedure, not to read characters. That is the mechanism behind the classic counting failures, and `count-r-strawberry` in the evaluation set measures it.

## Does the local tokenizer match the server?

`prompt_eval_count` is the number of tokens Ollama actually evaluated. If our tokenizer is the right one, the raw count must match exactly; the chat count is higher because the chat template adds role markers.

| sample | local tokenizer | ollama raw | ollama chat | template overhead |
|---|---|---|---|---|
| english-policy | 37 | 37 | 53 | 16 |
| python-code | 54 | 54 | 70 | 16 |
| hindi-devanagari | 54 | 54 | 70 | 16 |
| emoji | 15 | 15 | 31 | 16 |

Raw counts match exactly: **yes**. The chat template adds a fixed handful of tokens (`<|im_start|>`, role names, `<|im_end|>`); that overhead is real and is why an application should budget for the template, not just the text.

## Context-window arithmetic

- English: 4.79 chars/token → a 40,960-token window holds about **196,022 characters** (~35,640 words) of this kind of text.
- Hindi: 1.09 chars/token → a 40,960-token window holds about **44,752 characters** (~8,137 words) of this kind of text.
- A 3,000-token system prompt + 8 retrieved documents × 700 tokens + 12 turns × 400 tokens ≈ 10,800 tokens before the user's question; at 40,960 that is 26% of the window, and every turn re-sends the whole thing.

## Limitations of this inspection

- One vocabulary, three tokenizers; other models (Llama, Mistral) will differ.
- Token counts are exact, but *cost* is not implied: providers bill per token with different prices.
- The `chars÷4` heuristic is reported only to show how wrong a heuristic can be, not as a method.

