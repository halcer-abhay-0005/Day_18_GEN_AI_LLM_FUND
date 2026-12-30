# Context window: the failure is silent

Model `qwen3:8b`, needle `KIWI-7419` placed at the start or the end of a generated audit log. Same question every time; only document length, needle position and `num_ctx` change.

| case | needle at | prompt tokens | num_ctx | evaluated | dropped | needle found | latency |
|---|---|---|---|---|---|---|---|
| fits | end | 1234 | 4096 | 1250 | 0 | **yes** | 12.5 s |
| fits | start | 1197 | 4096 | 1213 | 0 | **yes** | 12.47 s |
| truncated | end | 9033 | 4096 | 2050 | 6983 | **yes** | 1.43 s |
| truncated | start | 8995 | 4096 | 2050 | 6945 | **no** | 22.28 s |
| truncated | start | 8995 | 8192 | 4098 | 4897 | **no** | 54.35 s |

## What happened

- Every over-long prompt was accepted without an error, and 3 of 5 requests had fewer tokens evaluated than we sent.
- The server keeps the **tail** and drops the oldest tokens. A needle at the end survives (9033→2050 tokens, still answered), while a needle at the start is lost as soon as the prompt is truncated.
- In these runs the evaluated prompt was capped near half of `num_ctx` (4096→2050, 4096→2050, 8192→4098). That cap is an Ollama implementation detail, not a portable contract: other servers raise an error, truncate differently, or charge for the full prompt anyway.
- The dangerous part is the silence: HTTP 200, plausible answer, no field saying 'I read only 2,050 of your 9,033 tokens'.

## What an application must do

1. Count tokens before sending (this project's tokenizer is exact for Qwen3).
2. Reserve room for the completion: `prompt_tokens + max_tokens <= num_ctx`, and check the server's effective cap rather than trusting the requested one.
3. Put instructions and the question at the **end** of the prompt, where truncation cannot reach them; put the least important context first.
4. Truncate deliberately (drop the oldest turns, re-rank retrieved chunks) instead of letting the server do it.
5. Log `prompt_eval_count`; a value that stops growing with input size is a truncation alarm.

## Limitations

- One model, one server build. The observed half-window cap may change between versions.
- The needle is a short unique string; retrieval of a paraphrase would be harder even without truncation, so this measures the window, not retrieval quality.

First version of this script assumed truncation removed the start and used only an end-positioned needle; it found the code even at 9,033 → 2,050 tokens. The assumption was wrong, so the experiment now varies position. 2 start-positioned case(s) failed as predicted.
