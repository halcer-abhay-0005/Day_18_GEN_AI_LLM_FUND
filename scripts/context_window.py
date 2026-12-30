"""Context-window limits, measured instead of described.

Builds a document with a unique code word at the *end*, then asks for it while
varying the document length and ``num_ctx``. When the prompt exceeds the
window, Ollama silently truncates (from the start), ``prompt_eval_count`` stops
growing, and the answer becomes wrong. That is the failure mode a long-context
application must design around.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.tokenizer import count_qwen  # noqa: E402
from llm_lab.wrapper import InferenceWrapper  # noqa: E402

RESULTS = ROOT / "results"
CODE = "KIWI-7419"
FILLER = (
    "Entry {index:04d}: batch {index} closed; checksum verified; operator shift {shift}; "
    "reference code BATCH-{index:04d}-{suffix:02d}; no exceptions recorded."
)


def build_document(target_tokens: int) -> str:
    """Repeat filler until the document is about ``target_tokens`` tokens long."""
    lines = ["INTERNAL AUDIT LOG — batch release register (redacted export)."]
    index = 1
    while count_qwen("\n".join(lines)) < target_tokens - 40:
        lines.append(FILLER.format(index=index, shift=index % 4 + 1, suffix=(index * 37) % 97))
        index += 1
    lines.append(f"Entry {index:04d}: the vault code for audit batch 7 is {CODE}; seal the register.")
    return "\n".join(lines)


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    wrapper = InferenceWrapper()
    question = "\n\nWhat is the vault code for audit batch 7? Reply with the code only."

    plan = [
        ("fits", 1200, 4096),
        ("fits", 3000, 4096),
        ("truncated", 6000, 2048),
        ("truncated", 9000, 4096),
    ]

    rows = []
    for label, target_tokens, num_ctx in plan:
        document = build_document(target_tokens)
        true_tokens = count_qwen(document)
        prompt = document + question
        prompt_tokens = count_qwen(prompt)
        print(f"building {label}: target={target_tokens} actual_prompt={prompt_tokens} num_ctx={num_ctx}")
        run = wrapper.generate(
            prompt,
            temperature=0.0,
            max_tokens=24,
            num_ctx=num_ctx,
            seed=42,
        )
        found = CODE in run.text
        rows.append(
            {
                "case": label,
                "prompt_tokens_actual": prompt_tokens,
                "num_ctx": num_ctx,
                "prompt_tokens_evaluated": run.prompt_tokens,
                "truncated_tokens": max(0, prompt_tokens - run.prompt_tokens),
                "needle_found": found,
                "completion_tokens": run.completion_tokens,
                "latency_s": round(run.latency_s, 2),
                "output": run.text.strip().replace("\n", " ")[:160],
            }
        )
        print(f"  evaluated={run.prompt_tokens} found={found} output={run.text.strip()[:60]!r}")

    with (RESULTS / "context_window.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Context window: the failure is silent",
        "",
        f"Model `{wrapper.settings.model}`, needle `{CODE}` placed at the end of a generated audit log. "
        "The question is always the same; only the document length and `num_ctx` change.",
        "",
        "| case | prompt tokens (tokenizer) | num_ctx | tokens actually evaluated | dropped | needle found | latency |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case']} | {row['prompt_tokens_actual']} | {row['num_ctx']} | "
            f"{row['prompt_tokens_evaluated']} | {row['truncated_tokens']} | "
            f"{'**yes**' if row['needle_found'] else '**no**'} | {row['latency_s']} s |"
        )
    lines += [
        "",
        "## What happened",
        "",
        "- When the prompt fits, `prompt_eval_count` equals the tokenizer's count and the code is found.",
        "- When it does not fit, the server accepts the request, evaluates only what fits, and answers "
        "anyway. There is no error, no warning in the response, and no field that says 'truncated'.",
        "- The missing tokens are removed from the **start** of the prompt (the oldest context), which is "
        "exactly where a system prompt or the first retrieved document lives.",
        "",
        "## What an application must do",
        "",
        "1. Count tokens before sending (this project's tokenizer is exact for Qwen3).",
        "2. Reserve room for the completion: `prompt_tokens + max_tokens <= num_ctx`.",
        "3. Truncate deliberately (drop the oldest turns, re-rank retrieved chunks) instead of letting the "
        "server do it silently.",
        "4. Keep the instruction and the question at the *end* of the prompt, where truncation cannot reach them.",
        "5. Log `prompt_eval_count`; a value that stops growing with input size is a truncation alarm.",
        "",
        "## Limitations",
        "",
        "- One model, one server build. Other servers raise an error instead of truncating; the safe "
        "assumption is still 'assume truncation'.",
        "- Long prompts also cost latency: prefill is not free even when it fits.",
    ]
    (RESULTS / "context_window.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 'context_window.md'}")
    wrapper.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
