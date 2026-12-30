# Architecture — one request, end to end

```
.env / environment
      │
      ▼
Settings (config.py)  ── validates ranges, rejects typos, never holds a literal key
      │
      ▼
InferenceWrapper (wrapper.py)
      │  builds GenerationParams (params.py)  → 400 on bad values
      │  retries retryable BackendError, logs every attempt
      ▼
Backend (client.py)  ── OllamaBackend  or  OpenAICompatibleBackend
      │
      ▼
GenerationResult  ── text, prompt/completion tokens, finish_reason, latency
      │
      ├──► results/runs.jsonl        (telemetry, one line per call)
      ▼
FastAPI (api.py)  ── 200 / 400 / 404 / 422 / 500 / 502, one error shape
```

## Modules

| module | responsibility | tested by |
|---|---|---|
| `config.py` | env/`.env` parsing, validation, redaction | `test_config.py` |
| `errors.py` | `ConfigError`, `SchemaError`, `NotFoundError`, `BackendError` | via other tests |
| `params.py` | `GenerationParams` validation (ranges, stop, budget) | `test_params.py` |
| `client.py` | HTTP to Ollama / OpenAI-compatible, error mapping | smoke + fake backend |
| `wrapper.py` | retries, telemetry, cost, prompt validation | `test_wrapper.py` |
| `tokenizer.py` | Qwen3 BPE + reference tokenizers + piece rendering | `test_tokenizer.py` |
| `evalset.py` | frozen cases, contexts, mechanical scorers | `test_evalset.py` |
| `evaluate.py` | runner, aggregation, report + chart | `test_evalset.py`, live run |
| `api.py` | endpoints, handlers, request ids, logging | `test_api.py` |

## Why this split

- **Configuration is a boundary, not a global.** Every script and the API build
  `Settings` the same way, so there is one place where a key could enter and one
  place to audit.
- **Validation happens before the network.** Bad parameters fail in
  microseconds with a 400 instead of costing a model call and a 500.
- **Backends are interchangeable.** The evaluation runner does not know whether
  it is talking to Ollama or a hosted endpoint; `LLM_BACKEND` decides.
- **The evaluation set is data, not code.** Prompts and scorers live in JSON,
  so they can be hashed, diffed and frozen independently of the runner.
- **Telemetry is append-only.** `results/runs.jsonl` is written by the wrapper,
  so even a failed call leaves evidence.

## Data files

| file | role |
|---|---|
| `data/eval_set.json` | 16 frozen cases with prompts, scorers and rationales |
| `data/eval_contexts.json` | the two fixed contexts (policy, audit log) |
| `results/runs.jsonl` | every call: params, tokens, latency, cost, error |
| `results/eval_runs.jsonl` | every evaluation sample with its score |
| `results/eval_meta.json` | model, configs, hashes, aggregates |

## Reproducing one number

Example: "the 9,033-token prompt was evaluated as 2,050 tokens".

1. `scripts/context_window.py` builds the document deterministically.
2. `llm_lab.tokenizer.count_qwen` gives 9,033 (exact for Qwen3).
3. The wrapper records `prompt_tokens` from Ollama's `prompt_eval_count` = 2,050.
4. `results/context_window.csv` has both numbers plus the answer.

No step depends on a value that is not on disk.
