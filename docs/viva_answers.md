# Technical viva — answers without notes

### 1. What does next-token prediction mean?

The model computes a probability distribution over the vocabulary for the next
token, conditioned on every token so far, and training maximises the log
probability of the token that actually came next. Generation repeats that step:
sample or arg-max one token, append it, run again.

Two consequences matter in practice. First, the model has no separate "answer"
step — an answer is just a long, high-probability continuation. Second, the
loss never sees the future: at position *t* only tokens `< t` are available,
which is what the causal mask enforces. In this repo the same objective appears
in Day 17's character Transformer; the difference here is scale and the
instruction-tuned chat template wrapped around the prompt.

### 2. Why can a fluent answer still be wrong?

Because fluency and truth are different objectives. The loss rewards the most
*plausible* continuation given the training distribution, and a confident,
well-formed falsehood is often more probable than a hedged truth. Three
mechanisms produce this:

- **Distributional gap:** the question is unlike anything in training (a
  fictional company's refund policy), so the model interpolates a plausible
  policy instead of abstaining. Measured by `closedbook-acme-refund`.
- **Tokenization blind spots:** the model never sees letters, only token ids.
  `strawberry` is `str | aw | berry`, so counting `r` requires a learned
  procedure rather than reading. Measured by `count-r-strawberry`.
- **Decoding pressure:** a request for a number ("how many days?") makes a
  number the most likely continuation, even when the model has no basis for it.

Fluency is evidence about the *form* of the training data, not about the
*truth* of this particular claim.

### 3. What is the difference between pretraining and fine-tuning?

Pretraining learns from raw text with next-token prediction and produces
general capability and knowledge; it is the expensive stage. Fine-tuning
continues training on a narrower, often labelled dataset — instruction/response
pairs for SFT, or a task-specific set — and mostly changes behaviour: format,
style, refusals, decision boundaries. Fine-tuning is cheap and does not
reliably add facts or fix a knowledge cutoff; instruction tuning is a special
case of supervised fine-tuning aimed at the assistant stance. Preference tuning
(RLHF/DPO) is a third stage that optimises rankings rather than exact tokens.
`docs/training_stages.md` has the full comparison.

### 4. How does a context window limit an application?

The window is a hard cap on `prompt + completion` tokens, and it is shared by
the system prompt, retrieved documents, conversation history and the answer.
Consequences:

- **Silent truncation.** Sending 9,033 tokens with `num_ctx=4096` produced a
  200 OK and a confident wrong answer; only 2,050 tokens were evaluated
  (`results/context_window.md`). The server kept the tail and dropped the
  oldest tokens, so a system prompt at the start is the first casualty.
- **Cost and latency grow with every turn**, because the whole history is
  re-sent; a chat is quadratic in tokens, not linear.
- **Design constraints:** budget tokens per section, put the question last,
  summarise or retrieve instead of pasting, and log `prompt_eval_count` so
  truncation is visible.

The tokenizer decides what "fits": the same 1,200 words can cost 1,500 tokens
in English and 4,000+ in Devanagari.

### 5. What is the difference between temperature and max tokens?

`temperature` divides the logits before softmax, changing the *shape of the
distribution* used to pick the next token: 0 is arg-max (deterministic,
repetitive), higher values flatten it (more variety, more errors). It affects
*which* tokens are chosen.

`max_tokens` (`num_predict` in Ollama) is a hard cap on *how many* tokens are
generated. It does not make the model concise; it cuts the output off, and the
response reports `finish_reason="length"`. Measured: the same prompt with
`max_tokens=12` stops mid-bullet, with 120 it finishes with `finish_reason=stop`.

They are independent: temperature changes the content, `max_tokens` changes the
length and can silently truncate the content. `top_p` is a third, related knob
that truncates the candidate set before sampling — at `top_p=0.1`, temperature
has little left to randomise.

## Bonus: why the API must not return a raw traceback

A traceback is an internal map: file paths, framework and library versions,
function names, SQL, and sometimes secrets or personal data from local
variables. It helps an attacker choose an exploit and confirms which stack you
run; it also exposes users to internals and is not a stable API contract. Log
the traceback with a request id and return the id — see
`docs/fastapi_errors.md` and the `GET /demo/boom` case in
`results/api_smoke.md`.
