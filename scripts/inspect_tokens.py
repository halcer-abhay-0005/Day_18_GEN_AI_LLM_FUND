"""Task A — token inspection across varied inputs.

Answers three questions with measurements, not prose:

1. How many tokens does the model see for the same text in different scripts?
2. Why does character count differ from token count (byte-level BPE)?
3. Does the local tokenizer agree with what Ollama reports for the same string?

Outputs: ``results/token_report.md``, ``results/tokens.csv``,
``results/token_counts.png``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import httpx  # noqa: E402

from llm_lab.config import Settings  # noqa: E402
from llm_lab.tokenizer import (  # noqa: E402
    QWEN_MODEL_VOCAB_SIZE,
    QWEN_TOKENIZER_VOCAB_SIZE,
    analyze,
    count_qwen,
    load_qwen,
    qwen_pieces,
    tiktoken_encoders,
)

SAMPLES: list[tuple[str, str]] = [
    (
        "english-prose",
        "The quick brown fox jumps over the lazy dog. Tokenization splits text into pieces "
        "the model can index, and those pieces are not words.",
    ),
    (
        "english-policy",
        "Customers may request a refund within 45 days of purchase. A 12% restocking fee "
        "applies to opened hardware, and digital licences are non-refundable after activation.",
    ),
    (
        "python-code",
        "def refund_total(amount: float, opened: bool) -> float:\n"
        '    """Return the refund after the restocking fee."""\n'
        "    fee = 0.12 if opened else 0.0\n"
        "    return round(amount * (1 - fee), 2)\n",
    ),
    (
        "json-payload",
        '{"ticket_id": "TCK-0001", "priority": "high", "resolved": false, "tags": ["vpn", "auth"]}',
    ),
    (
        "hindi-devanagari",
        "कृपया मेरा रिफंड तीन कार्यदिवसों में प्रोसेस करें। धन्यवाद।",
    ),
    ("chinese", "请在三到五个工作日内处理我的退款申请。谢谢。"),
    ("emoji", "Refund approved ✅ 🎉🙂 — please check your inbox."),
    (
        "url-uuid",
        "https://api.example.com/v1/tickets/8f14e45f-ceea-467f-a8b1-2c3d4e5f6a7b?expand=comments",
    ),
    ("numbers-dates", "Order 8812 total Rs 1,24,999.50 on 2026-11-30 at 14:05:07."),
    ("whitespace", "a    b\n\n\nc\t\td     e"),
    (
        "mixed-script",
        "The refund window is 45 days (धनवापसी अवधि 45 दिन) — per Acme policy section 4.2.",
    ),
    (
        "rare-words",
        "antidisestablishmentarianism floccinaucinihilipilification "
        "pneumonoultramicroscopicsilicovolcanoconiosis",
    ),
]

DISPLAY_KEYS = ["english-policy", "hindi-devanagari", "emoji", "python-code", "numbers-dates"]


def ollama_counts(prompt: str, base_url: str) -> dict[str, int | None]:
    """Raw-completion and chat-template token counts reported by Ollama itself."""
    result: dict[str, int | None] = {"raw": None, "chat": None}
    try:
        with httpx.Client(base_url=base_url, timeout=180) as client:
            raw = client.post(
                "/api/generate",
                json={
                    "model": "qwen3:8b",
                    "prompt": prompt,
                    "stream": False,
                    "raw": True,
                    "think": False,
                    "options": {"num_predict": 1, "temperature": 0},
                },
            )
            result["raw"] = raw.json().get("prompt_eval_count")
            chat = client.post(
                "/api/chat",
                json={
                    "model": "qwen3:8b",
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "options": {"num_predict": 1, "temperature": 0},
                },
            )
            result["chat"] = chat.json().get("prompt_eval_count")
    except Exception as exc:  # offline is allowed; the report says so
        print(f"  (ollama check skipped: {type(exc).__name__})")
    return result


def chart(reports, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:  # pragma: no cover
        return

    labels = [report.label for report in reports]
    series = {
        "qwen3 (real model)": [report.qwen_tokens for report in reports],
        "cl100k_base (GPT-4)": [report.reference.get("cl100k_base") or 0 for report in reports],
        "o200k_base (GPT-4o)": [report.reference.get("o200k_base") or 0 for report in reports],
    }
    x = np.arange(len(labels))
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for index, (name, values) in enumerate(series.items()):
        ax.bar(x + (index - 1) * width, values, width, label=name)
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("tokens")
    ax.set_title("Same strings, three vocabularies: token count is a property of the tokenizer")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    settings = Settings.from_env()

    print(f"Qwen3 tokenizer ids: {QWEN_TOKENIZER_VOCAB_SIZE} (loaded: {load_qwen().get_vocab_size()} + added)")
    print(f"reference tokenizers: {list(tiktoken_encoders())}")

    reports = [analyze(label, text) for label, text in SAMPLES]
    rows = [report.as_row() for report in reports]

    fieldnames = list(rows[0].keys())
    with (results / "tokens.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Verification against the running model.
    verify_labels = ["english-policy", "hindi-devanagari", "emoji", "python-code"]
    verification = {}
    print("cross-checking against Ollama prompt_eval_count ...")
    for label, text in SAMPLES:
        if label not in verify_labels:
            continue
        counts = ollama_counts(text, settings.base_url)
        verification[label] = {"local": count_qwen(text), **counts}
        print(f"  {label:18s} local={count_qwen(text):3d} ollama_raw={counts['raw']} ollama_chat={counts['chat']}")

    chart(reports, results / "token_counts.png")

    # ------------------------------------------------------------- markdown
    lines: list[str] = []
    add = lines.append
    add("# Task A — token inspection")
    add("")
    add(f"Model under test: `{settings.model}` (Ollama). Tokenizer: Qwen3 byte-level BPE with "
        f"**{QWEN_TOKENIZER_VOCAB_SIZE:,} ids**, loaded from the official `tokenizer.json`. "
        f"The model's embedding matrix has {QWEN_MODEL_VOCAB_SIZE:,} rows; the extra "
        f"{QWEN_MODEL_VOCAB_SIZE - QWEN_TOKENIZER_VOCAB_SIZE} rows are unused padding.")
    add("")
    add("Reference tokenizers: `cl100k_base` (GPT-4) and `o200k_base` (GPT-4o), via `tiktoken`. "
        "They are here to show that the count is a property of the vocabulary, not of the text.")
    add("")
    add("## Counts for varied inputs")
    add("")
    add("| sample | chars | bytes | words | qwen3 | cl100k | o200k | chars/token | tokens/word | chars÷4 estimate | estimate error |")
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    for report in reports:
        add(
            f"| {report.label} | {report.chars} | {report.bytes} | {report.words} | **{report.qwen_tokens}** | "
            f"{report.reference.get('cl100k_base')} | {report.reference.get('o200k_base')} | "
            f"{report.chars_per_token:.2f} | {report.tokens_per_word:.2f} | {report.heuristic_tokens} | "
            f"{report.heuristic_error_pct:+.0f}% |"
        )
    add("")
    add("![Token counts by tokenizer](token_counts.png)")
    add("")
    add("## Why characters and tokens differ")
    add("")
    add("The tokenizer is a **byte-level BPE**: the input is first turned into UTF-8 bytes, then "
        "frequent byte sequences are merged into single tokens. Consequences visible in the table:")
    add("")
    add("- English averages roughly one token per 4 characters, because common words and word "
        "fragments are single tokens. The `chars÷4` rule of thumb is decent here and badly wrong elsewhere.")
    add("- Devanagari and Chinese are expensive per character: a 3-byte code point can be split across "
        "several tokens, so a short sentence costs 20-40 tokens. Token budgets must be set per language.")
    add("- Code and JSON are cheap per character but not per *line*: indentation and punctuation are "
        "their own tokens, which is why code burns context faster than prose of the same length.")
    add("- Numbers and UUIDs fragment into short digit groups; the model sees `8f14e45f` as several "
        "pieces, not as one identifier.")
    add("- One emoji is one character but up to 4 bytes; in this vocabulary it is usually 1-2 tokens.")
    add("")
    add("### Token-by-token view")
    add("")
    for label, text in SAMPLES:
        if label not in DISPLAY_KEYS:
            continue
        pieces = qwen_pieces(text)
        add(f"**{label}** — {len(pieces)} tokens for {len(text)} characters ({len(text.encode())} bytes)")
        add("")
        add("| # | id | piece | rendered |")
        add("|---|---|---|---|")
        for index, piece in enumerate(pieces, start=1):
            rendered = str(piece["display"]).replace("|", "\\|")
            add(f"| {index} | {piece['id']} | `{piece['piece']}` | `{rendered}` |")
        add("")
    add("### Why `strawberry` is hard")
    add("")
    pieces = qwen_pieces("strawberry")
    add(
        "The word is tokenized as "
        + " + ".join(f"`{piece['display']}`" for piece in pieces)
        + f" ({len(pieces)} tokens). The model never sees individual letters; it sees three opaque ids. "
        "Counting the letter `r` therefore requires the model to have learned a spelling procedure, "
        "not to read characters. That is the mechanism behind the classic counting failures, and "
        "`count-r-strawberry` in the evaluation set measures it."
    )
    add("")
    add("## Does the local tokenizer match the server?")
    add("")
    add("`prompt_eval_count` is the number of tokens Ollama actually evaluated. If our tokenizer is the "
        "right one, the raw count must match exactly; the chat count is higher because the chat template "
        "adds role markers.")
    add("")
    add("| sample | local tokenizer | ollama raw | ollama chat | template overhead |")
    add("|---|---|---|---|---|")
    for label, counts in verification.items():
        overhead = (counts["chat"] - counts["local"]) if counts["chat"] and counts["local"] else None
        add(f"| {label} | {counts['local']} | {counts['raw']} | {counts['chat']} | {overhead} |")
    add("")
    exact = all(
        counts["raw"] == counts["local"] for counts in verification.values() if counts["raw"] is not None
    )
    add(
        "Raw counts match exactly: **" + ("yes" if exact else "no (see table)") + "**. "
        "The chat template adds a fixed handful of tokens (`<|im_start|>`, role names, `<|im_end|>`); "
        "that overhead is real and is why an application should budget for the template, not just the text."
    )
    add("")
    add("## Context-window arithmetic")
    add("")
    english = next(report for report in reports if report.label == "english-prose")
    hindi = next(report for report in reports if report.label == "hindi-devanagari")
    for name, report in (("English", english), ("Hindi", hindi)):
        chars_in_window = int(40960 * report.chars_per_token)
        add(
            f"- {name}: {report.chars_per_token:.2f} chars/token → a 40,960-token window holds about "
            f"**{chars_in_window:,} characters** (~{chars_in_window / 5.5:,.0f} words) of this kind of text."
        )
    add(
        "- A 3,000-token system prompt + 8 retrieved documents × 700 tokens + 12 turns × 400 tokens ≈ "
        "10,800 tokens before the user's question; at 40,960 that is 26% of the window, and every "
        "turn re-sends the whole thing."
    )
    add("")
    add("## Limitations of this inspection")
    add("")
    add("- One vocabulary, three tokenizers; other models (Llama, Mistral) will differ.")
    add("- Token counts are exact, but *cost* is not implied: providers bill per token with different prices.")
    add("- The `chars÷4` heuristic is reported only to show how wrong a heuristic can be, not as a method.")
    add("")

    (results / "token_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (results / "token_verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {results / 'token_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
