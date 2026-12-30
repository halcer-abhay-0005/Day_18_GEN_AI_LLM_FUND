# Results index

Every file here was produced by a script in `../scripts/` and is committed as
evidence. Nothing was edited by hand.

| file | produced by | what it shows |
|---|---|---|
| `token_report.md` | `inspect_tokens.py` | 12 samples × 3 tokenizers, token-by-token view, server verification, context arithmetic |
| `tokens.csv` | `inspect_tokens.py` | same counts, machine-readable |
| `token_verification.json` | `inspect_tokens.py` | local tokenizer vs Ollama `prompt_eval_count` |
| `token_counts.png` | `inspect_tokens.py` | tokens per sample for Qwen3 / cl100k / o200k |
| `embedding_similarity.md` | `embed_demo.py` | cosine matrix interpretation, 768-d |
| `embeddings.csv` | `embed_demo.py` | vectors' norms and pairwise cosines |
| `embedding_similarity.png` | `embed_demo.py` | heatmap |
| `generation_controls.md` | `controlled_generation.py` | temperature, seed, top-p, max_tokens, stop, thinking — verbatim outputs |
| `generation_controls.csv` | `controlled_generation.py` | one row per call with params and latency |
| `context_window.md` | `context_window.py` | needle at start/end, 1.2k–9k tokens, silent truncation |
| `context_window.csv` | `context_window.py` | tokenizer count vs evaluated count vs answer |
| `eval_summary.md` | `run_eval.py` / `report_eval.py` | 96 samples, pass rates, per-case matrix, every failure verbatim |
| `eval_runs.jsonl` | `run_eval.py` | all 96 samples as they happened (source of truth) |
| `eval_detail.csv` | `run_eval.py` | same rows, spreadsheet-friendly |
| `eval_meta.json` | `run_eval.py` | model, configs, hashes, aggregates, latency |
| `eval_by_category.png` | `run_eval.py` | pass rate by category and config |
| `eval_log.txt` | `run_eval.py` | per-call console log |
| `runs.jsonl` | `InferenceWrapper` | every model call: params, tokens, latency, cost, errors |
| `api_smoke.md` | `api_smoke.py` | 17 real HTTP exchanges incl. 400/404/422/500 |
| `api_smoke.json` | `api_smoke.py` | same exchanges, machine-readable |
| `api_server_log_excerpt.txt` | `api_smoke.py` + log | proof the 500 traceback stays server-side with the request id |
| `test_output.txt` | `make test` | 105 passing tests |

`api_server.log` is git-ignored (verbose); the excerpt keeps the relevant part.

To rebuild the evaluation report from `eval_runs.jsonl` without re-running the
model: `make report`.
