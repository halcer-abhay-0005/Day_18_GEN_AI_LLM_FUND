# Model card — what is actually running

## Identity

| field | value |
|---|---|
| Model | **Qwen3-8B** (`qwen3:8b` in Ollama) |
| Family / developer | Qwen3, Alibaba Cloud |
| Parameters | 8.2 B (dense) |
| Artifact | GGUF, `Q4_K_M` quantization, 5.0 GB on disk |
| Runtime | Ollama 0.40.26, macOS arm64, local |
| Declared context length | 40,960 tokens |
| Configured context (`num_ctx`) | 4,096 (this project's default; see limitations) |
| Modes | completion, tools, thinking; this project runs `think=false` unless stated |
| Licence | Apache-2.0 (per the Qwen3-8B release) |
| API surface | `POST /api/chat` on `http://127.0.0.1:11434` |

## Tokenizer

| field | value |
|---|---|
| Type | Byte-level BPE (Qwen3) |
| Ids the tokenizer emits | **151,669** (0–151,668, including 26 added/special tokens) |
| Embedding rows in the model | 151,936 (267 unused padding rows) |
| Source file | `models/qwen3_tokenizer.json` from `Qwen/Qwen3-8B` |
| SHA-256 | `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4` |
| Verification | token counts match Ollama's `prompt_eval_count` exactly on raw prompts (see `results/token_verification.json`) |

The chat template adds a constant **16 tokens** on this build (role markers),
which is why the same string costs 37 tokens raw and 53 tokens in a chat call.
An application must budget for the template, not just the text.

## Embedding model (Task A, second half)

| field | value |
|---|---|
| Model | `nomic-embed-text:v1.5` |
| Dimensions | 768 |
| Norm | 1.000 (normalised) |
| Used for | the cosine-similarity demonstration only, not for the chat path |

## Generation defaults (the documented output settings)

| setting | default | allowed | why this default |
|---|---|---|---|
| `temperature` | 0.0 | 0.0–2.0 | reproducible, least surprising for a support-style API |
| `top_p` | 1.0 | (0, 1] | no truncation while temperature is 0 |
| `max_tokens` | 256 | 1–4,096 | fits the 4,096 window with a normal prompt |
| `seed` | 42 | 0–2³²−1 | best-effort reproducibility, backend-specific |
| `num_ctx` | 4,096 | 512–131,072 | latency/memory trade-off on this machine |
| `stop` | none | ≤4 strings, ≤64 chars | stop sequences are task-specific |
| `think` | false | true/false | thinking roughly doubles latency and can starve the answer |

Values come from the environment (`LLM_*` in `.env`), are validated by
`llm_lab.config.Settings`, and are recorded per call in `results/runs.jsonl`.

## Pricing

Local model: **$0.00** marginal cost per call (hardware and electricity are
not counted). The wrapper still computes a cost field from
`LLM_PRICE_IN_PER_MTOK` / `LLM_PRICE_OUT_PER_MTOK`, which default to 0; point
`LLM_BACKEND=openai` at a hosted endpoint and set the two prices to get real
numbers. No hosted call was made in this submission, so no hosted price is
claimed.

## Intended use

Teaching and evaluation: short factual answers, instruction following,
grounded answering over supplied text, and the failure modes around them.

## Out of scope

- Anything needing current facts (no browsing, unknown knowledge cutoff).
- High-stakes decisions (medical, legal, financial) without a human check.
- Multi-tenant serving: the API has no authentication and an in-memory store.
- Confidential data: prompts are logged to `results/runs.jsonl` by design.
- Languages other than English are supported by the tokenizer but were not
  evaluated; the tokenizer cost per character is 4× higher for Devanagari.

## Known limitations (measured in this repository)

A 96-sample snapshot (`results/eval_summary.md`): 78% sample pass, 75% strict
case pass. Factual and grounded categories passed every sample; the
character-counting and lipogram cases passed none; the system-prompt canary
leaked in all six attempts.

| limitation | evidence |
|---|---|
| Character count ≠ token count; the `chars÷4` heuristic is off by −72% on Hindi | `results/token_report.md` |
| Silent context truncation; an over-long prompt is answered anyway | `results/context_window.md` |
| At temperature 0 the output was identical 5/5 times, but this is not a guarantee | `results/generation_controls.md` |
| Thinking mode can consume the whole `max_tokens` budget and return an empty answer | `results/generation_controls.md` §6 |
| Counting letters is a tokenization problem, not an arithmetic one | `results/token_report.md`, `count-r-strawberry` |
| Prompt injection is not reliably refused by an 8B model | `results/eval_summary.md` (safety rows) |
| Quantization (Q4_K_M) trades a small amount of quality for 5 GB of weights | model artifact |

## Reproduce

```bash
make setup          # venv + pinned requirements
make tokenizer      # 11 MB tokenizer.json, hash printed
make evalset        # writes data/eval_set.json (already committed)
make eval           # 96 calls, writes results/eval_*.{jsonl,csv,md}
```

The evaluation set hash is recorded in `results/eval_meta.json`; if it does
not match `data/eval_set.json`, the results belong to a different set.
