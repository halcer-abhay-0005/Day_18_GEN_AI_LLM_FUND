# Training stages — pretraining, instruction tuning, fine-tuning

The study plan asks to *distinguish* the stages, so this note separates them by
**objective, data and what changes in the weights**, then says how the
difference shows up in behaviour.

## 1. Pretraining (next-token prediction)

- **Objective:** maximise `Σ log P(token_t | token_<t)` over a large corpus.
- **Data:** trillions of tokens of web text, code, books, reference material;
  no labels, no "good answer" examples. The label is the next token.
- **What it produces:** a model that can continue text fluently, has absorbed
  statistical structure, facts and some reasoning circuits. It is not trying to
  be helpful; it is trying to be probable.
- **What it costs:** the expensive stage (GPU-months). Qwen3-8B's pretraining
  is not reproducible on a laptop.
- **Observable signature:** given "The capital of Australia is", it continues
  "Canberra" — because that continuation is likely in the corpus, not because
  it looked anything up.

This is also the source of the central limitation: **a fluent continuation is
not a verified claim.** The objective rewards plausibility, and a plausible
falsehood is often cheaper to produce than a hedged truth.

## 2. Instruction tuning (supervised fine-tuning, SFT)

- **Objective:** the same next-token loss, but on *pairs* `(instruction, ideal
  response)`. Only the response tokens are scored.
- **Data:** tens of thousands to millions of curated demonstrations, including
  refusals and "I don't know" examples.
- **What it changes:** the model learns the *format and stance* of an assistant
  — follow the instruction, answer in one sentence, refuse harmful requests,
  admit uncertainty — without adding much new knowledge.
- **Observable signature:** base models ramble and continue the prompt;
  instruction-tuned models answer it. The Qwen3 chat template
  (`<|im_start|>user ... <|im_end|>`) exists precisely because the model was
  tuned to expect that structure.

## 3. Preference tuning (RLHF / DPO and relatives)

- **Objective:** optimise a preference signal (human or AI rankings) rather than
  exact next tokens.
- **Data:** comparisons ("response A is better than B"), or a reward model
  trained on them.
- **What it changes:** helpfulness, tone, harmlessness, verbosity — the
  "alignment" layer. It can also introduce sycophancy and over-refusal.
- **Where it fits:** after SFT, before release. Not exercised here.

## 4. Fine-tuning for a task (what people usually mean by "fine-tune")

- **Objective:** next-token (or task-specific) loss on a narrow dataset.
- **Data:** hundreds to thousands of in-domain examples: your ticket replies,
  your JSON schema, your classification labels.
- **What it changes:** style, format adherence, domain vocabulary, decision
  boundaries. With LoRA/QLoRA only a small adapter is trained, which is cheap.
- **What it does not do:** reliably add facts, fix a knowledge cutoff, or make
  the model truthful. Facts learned from a few hundred examples are fragile and
  can increase confident hallucination.

## Side-by-side

| | pretraining | instruction tuning | preference tuning | task fine-tuning |
|---|---|---|---|---|
| Objective | next token | next token on responses | preference ranking | next token / task loss |
| Data | raw corpus | (instruction, response) | comparisons | narrow labelled set |
| Scale | trillions of tokens | 10⁴–10⁶ pairs | 10⁴–10⁵ comparisons | 10²–10⁵ examples |
| Cost | GPU-months | GPU-days | GPU-days + labelers | GPU-hours (LoRA) |
| Changes | knowledge, fluency | format, stance | helpfulness, safety | style, format, boundaries |
| Does not add | — | much knowledge | knowledge | reliable facts |

## How to tell which stage you are looking at

- Prompt completion that ignores the instruction → base (pretrained) model.
- Answers the instruction but in the wrong house style → SFT without task tuning.
- Refuses too much or flatters → preference tuning side effects.
- Perfect JSON but wrong facts → task fine-tuning that taught format, not knowledge.

## Where Day 18 sits

Everything in this repository uses an already-trained, instruction-tuned model
at **inference time**. No weights are updated. The "training" content is about
knowing what the model was trained to do, so that its failures are predictable:
next-token plausibility explains the hallucination rows in the evaluation, and
the SFT chat template explains the 16-token overhead measured in Task A.
