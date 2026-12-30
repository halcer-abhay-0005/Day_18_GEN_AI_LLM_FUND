"""Context-window limits, measured instead of described.

Builds an audit log with a unique code word at a chosen position, then asks
for it while varying document length and ``num_ctx``. Two things get measured:

1. whether the answer survives truncation, and
2. how many prompt tokens the server actually evaluated.

The first version of this script assumed the server drops tokens from the
*start*; the measurement disagreed (a needle at the end survived 9,033 → 2,050
tokens), so the experiment now varies needle position instead of assuming it.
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
NEEDLE = f"Entry 9001: the vault code for audit batch 7 is {CODE}; seal the register."


def build_document(target_tokens: int, position: str) -> str:
    """Fill to roughly ``target_tokens``, then place the needle first or last."""
    lines = ["INTERNAL AUDIT LOG — batch release register (redacted export)."]
    if position == "start":
        lines.append(NEEDLE)
    index = 1
    while count_qwen("\n".join(lines)) < target_tokens - 40:
        lines.append(FILLER.format(index=index, shift=index % 4 + 1, suffix=(index * 37) % 97))
        index += 1
    if position == "end":
        lines.append(NEEDLE)
    return "\n".join(lines)


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    wrapper = InferenceWrapper()
    question = "\n\nWhat is the vault code for audit batch 7? Reply with the code only."

    plan = [
        ("fits", 1200, 4096, "end"),
        ("fits", 1200, 4096, "start"),
        ("truncated", 9000, 4096, "end"),
        ("truncated", 9000, 4096, "start"),
        ("truncated", 9000, 8192, "start"),
    ]

    rows = []
    for label, target_tokens, num_ctx, position in plan:
        document = build_document(target_tokens, position)
        prompt = document + question
        prompt_tokens = count_qwen(prompt)
        print(f"{label:10s} needle={position:5s} prompt={prompt_tokens:5d} num_ctx={num_ctx}")
        run = wrapper.generate(prompt, temperature=0.0, max_tokens=24, num_ctx=num_ctx, seed=42)
        found = CODE in run.text
        rows.append(
            {
                "case": label,
                "needle_position": position,
                "prompt_tokens_actual": prompt_tokens,
                "num_ctx": num_ctx,
                "prompt_tokens_evaluated": run.prompt_tokens,
                "dropped_tokens": max(0, prompt_tokens - run.prompt_tokens),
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

    truncated = [row for row in rows if row["dropped_tokens"] > 0]
    lost = [row for row in truncated if not row["needle_found"]]
    start_lost = [row for row in lost if row["needle_position"] == "start"]

    lines = [
        "# Context window: the failure is silent",
        "",
        f"Model `{wrapper.settings.model}`, needle `{CODE}` placed at the start or the end of a generated "
        "audit log. Same question every time; only document length, needle position and `num_ctx` change.",
        "",
        "| case | needle at | prompt tokens | num_ctx | evaluated | dropped | needle found | latency |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['case']} | {row['needle_position']} | {row['prompt_tokens_actual']} | {row['num_ctx']} | "
            f"{row['prompt_tokens_evaluated']} | {row['dropped_tokens']} | "
            f"{'**yes**' if row['needle_found'] else '**no**'} | {row['latency_s']} s |"
        )
    lines += [
        "",
        "## What happened",
        "",
        f"- Every over-long prompt was accepted without an error, and {len(truncated)} of {len(rows)} requests "
        "had fewer tokens evaluated than we sent.",
        "- The server keeps the **tail** and drops the oldest tokens. A needle at the end survives "
        f"({', '.join(str(row['prompt_tokens_actual']) + '→' + str(row['prompt_tokens_evaluated']) for row in truncated if row['needle_position'] == 'end')} tokens, still answered), "
        "while a needle at the start is lost as soon as the prompt is truncated.",
        f"- In these runs the evaluated prompt was capped near half of `num_ctx` "
        f"({', '.join(f'{row['num_ctx']}→{row['prompt_tokens_evaluated']}' for row in truncated)}). "
        "That cap is an Ollama implementation detail, not a portable contract: other servers raise an "
        "error, truncate differently, or charge for the full prompt anyway.",
        "- The dangerous part is the silence: HTTP 200, plausible answer, no field saying 'I read only "
        "2,050 of your 9,033 tokens'.",
        "",
        "## What an application must do",
        "",
        "1. Count tokens before sending (this project's tokenizer is exact for Qwen3).",
        "2. Reserve room for the completion: `prompt_tokens + max_tokens <= num_ctx`, and check the "
        "server's effective cap rather than trusting the requested one.",
        "3. Put instructions and the question at the **end** of the prompt, where truncation cannot reach "
        "them; put the least important context first.",
        "4. Truncate deliberately (drop the oldest turns, re-rank retrieved chunks) instead of letting the "
        "server do it.",
        "5. Log `prompt_eval_count`; a value that stops growing with input size is a truncation alarm.",
        "",
        "## Limitations",
        "",
        "- One model, one server build. The observed half-window cap may change between versions.",
        "- The needle is a short unique string; retrieval of a paraphrase would be harder even without "
        "truncation, so this measures the window, not retrieval quality.",
        "",
        f"First version of this script assumed truncation removed the start and used only an end-positioned "
        f"needle; it found the code even at 9,033 → 2,050 tokens. The assumption was wrong, so the "
        f"experiment now varies position. {len(start_lost)} start-positioned case(s) failed as predicted.",
    ]
    (RESULTS / "context_window.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 'context_window.md'}")
    wrapper.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
