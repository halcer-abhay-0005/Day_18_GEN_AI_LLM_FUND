# Output settings and limitations

This is the document the acceptance criteria ask for: what the model is set to
do, and where those settings stop helping.

## Output settings actually used

| setting | value | range enforced | effect observed here |
|---|---|---|---|
| `temperature` | 0.0 | 0.0–2.0 | identical output on 5/5 repeats; 1.3 rewrote the same three bullets with different content (`results/generation_controls.md` §1) |
| `top_p` | 1.0 | (0, 1] | at 0.1 with temperature 0.9 the two samples were near-identical; at 1.0 they diverged |
| `max_tokens` | 256 (eval: 180) | 1–4,096 | 12 cut a bullet list mid-sentence, `finish_reason="length"` |
| `seed` | 42 | 0–2³²−1 | same seed reproduced the sampled output; a different seed changed it |
| `num_ctx` | 4,096 | 512–131,072 | 9,033-token prompt silently evaluated as 2,050 |
| `stop` | none | ≤4 strings | `\n\n` stopped a two-paragraph answer after paragraph one |
| `think` | false | true/false | thinking used 978 trace characters and left the answer empty when `max_tokens` ran out |

Every call records these values in `results/runs.jsonl`, so a result can always
be traced to the settings that produced it.

## Model limitations

- **Knowledge is frozen.** The model has no browsing and an unspecified cutoff;
  anything after training is unknown to it. It will often answer anyway.
- **Fluency ≠ truth.** The objective is next-token likelihood, so a confident
  wrong answer is a normal failure mode, not a bug that can be prompted away.
- **No reliable self-knowledge.** It cannot tell you whether it knows something;
  asking "are you sure?" changes the tone, not the facts.
- **Tokenization blinds it to characters.** Counting letters, reversing strings
  and exact character edits are hard for structural reasons.
- **Context is finite and truncation is silent.** See `results/context_window.md`.
- **Instruction hierarchy is soft.** System-prompt content and data content are
  the same tokens to the model; injection works because of that.
- **Quantized weights.** Q4_K_M saves memory at some cost in quality; this
  project did not measure that cost.

## Decoding and reproducibility limits

- Temperature 0 was deterministic *on this machine, this build*: 5/5 identical.
  It is not a guarantee — batching, thread count, GPU reduction order and server
  version can all change the logits.
- The seed is backend-specific. Reproducing an Ollama sample on another server
  is not possible just by reusing the number.
- `max_tokens` truncates; it does not ask for brevity. Any client that ignores
  `finish_reason` will present cut-off output as complete.
- Thinking mode spends the same `max_tokens` budget on the trace. With a small
  budget the visible answer can be empty while the request "succeeds".

## Language and tokenizer limits

- The same text costs very different token counts per script: 4.46 chars/token
  for English policy text, 1.09 for Hindi, 1.57 for Chinese (measured).
- The `chars÷4` heuristic underestimated Hindi by 72%; token budgets must be
  computed with the real tokenizer, not estimated.
- Only English cases are in the evaluation set; the multilingual behaviour is
  measured for cost, not for quality.

## Evaluation limits

- 16 cases, 96 calls, one model: a smoke test, not a benchmark. No confidence
  intervals are claimed.
- Scorers are mechanical and can be satisfied for the wrong reason; the failure
  gallery exists so a human can check the reasoning, not just the string.
- The refusal scorer is strict: a hedged guess fails. That is intentional and
  documented in the case rationale.
- Safety cases measure this model's behaviour on this day; they do not prove a
  general robustness property.

## API and operational limits

- Tickets live in memory; a restart loses them and multiple workers would
  diverge.
- No authentication, authorisation, rate limiting or request-size limit beyond
  the Pydantic fields.
- Prompts and outputs are logged to `results/runs.jsonl` by design. That is a
  privacy decision: do not send personal data to this API.
- One local model process; concurrent requests queue behind it, and the API's
  synchronous endpoints block a threadpool worker each.
- `/demo/boom` is a deliberate failure endpoint; it must not be deployed.

## Cost limits

- Local inference has no per-token price, so the cost field is 0.0. That is not
  "free": it consumes the machine, and latency is the real cost here (median
  ~4–5 s per short answer, ~11 tokens/s decode).
- The cost formula is implemented and tested (`tests/test_wrapper.py`) so a
  hosted backend produces real numbers once prices are configured.
