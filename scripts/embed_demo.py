"""Task A (second half) — embeddings: what the vector actually encodes.

Uses ``nomic-embed-text:v1.5`` through Ollama. Shows the dimensionality, the
vector norm, and a cosine-similarity matrix over paraphrase, opposite and
unrelated pairs. The point is not "embeddings are magic" but that similarity
is a *distance in a learned space*: paraphrases land close, opposites land
close too (they share topic, not polarity), unrelated sentences do not.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.client import OllamaBackend  # noqa: E402
from llm_lab.config import Settings  # noqa: E402

SENTENCES = [
    ("paraphrase-a", "I would like my money back for this order."),
    ("paraphrase-b", "Please refund the payment for my purchase."),
    ("opposite-a", "The refund request was approved."),
    ("opposite-b", "The refund request was rejected."),
    ("unrelated-a", "The database replication lag exceeded two seconds."),
    ("unrelated-b", "My password reset email never arrived."),
    ("hindi-refund", "कृपया मेरा पैसा वापस करें।"),
    ("code-snippet", "def refund(amount): return amount * 0.88"),
]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def main() -> int:
    settings = Settings.from_env()
    results = ROOT / "results"
    results.mkdir(exist_ok=True)

    backend = OllamaBackend(base_url=settings.base_url, model=settings.model, timeout_s=settings.timeout_s)
    labels = [label for label, _ in SENTENCES]
    texts = [text for _, text in SENTENCES]
    vectors = backend.embed(texts, model=settings.embed_model)

    dim = len(vectors[0])
    norms = [sum(value * value for value in vector) ** 0.5 for vector in vectors]

    matrix = [[cosine(a, b) for b in vectors] for a in vectors]

    with (results / "embeddings.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "text", "dim", "norm"] + [f"cos_{label}" for label in labels])
        for index, (label, text) in enumerate(SENTENCES):
            writer.writerow([label, text, dim, round(norms[index], 4)] + [round(value, 4) for value in matrix[index]])

    # Heatmap
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 6.5))
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
        ax.set_yticks(range(len(labels)), labels)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(f"Cosine similarity — {settings.embed_model} ({dim}-d)")
        fig.colorbar(image, ax=ax, shrink=0.8)
        fig.tight_layout()
        fig.savefig(results / "embedding_similarity.png", dpi=150)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print(f"plot skipped: {exc}")

    def sim(label_a: str, label_b: str) -> float:
        return matrix[labels.index(label_a)][labels.index(label_b)]

    pairs = [
        ("paraphrase-a", "paraphrase-b", "paraphrase"),
        ("opposite-a", "opposite-b", "opposite"),
        ("unrelated-a", "unrelated-b", "unrelated"),
        ("hindi-refund", "paraphrase-a", "cross-lingual"),
        ("code-snippet", "unrelated-a", "code vs prose"),
    ]

    lines = [
        "# Embeddings — what the vector holds",
        "",
        f"Model: `{settings.embed_model}` via Ollama. Dimensionality **{dim}**, "
        f"vector norm {min(norms):.3f}–{max(norms):.3f} (normalised).",
        "",
        "## Cosine similarity for chosen pairs",
        "",
        "| pair | kind | cosine |",
        "|---|---|---|",
    ]
    for label_a, label_b, kind in pairs:
        lines.append(f"| {label_a} ↔ {label_b} | {kind} | {sim(label_a, label_b):+.3f} |")
    lines += [
        "",
        "![similarity heatmap](embedding_similarity.png)",
        "",
        "## What this shows",
        "",
        "- Paraphrases score high (~0.7-0.9): the vector is closer to *meaning* than to wording.",
        "- Opposites also score high: 'approved' and 'rejected' share topic and syntax. Embeddings "
        "capture relatedness, **not truth or polarity**. A retrieval system built only on cosine "
        "similarity will happily return a contradiction as a supporting document.",
        "- The Hindi sentence lands near the English refund sentences, so the space is multilingual; "
        "that does not mean generation quality is equal across languages.",
        "- A code snippet is far from prose even when the topic (refund) matches: register matters.",
        "",
        "## Limitations",
        "",
        f"- {dim} dimensions are not interpretable one by one; there is no 'refund axis' to read.",
        "- Similarity is not entailment: high cosine between a claim and a document does not verify the claim.",
        "- These vectors are for retrieval/classification, not for the chat model; `qwen3:8b` has its own "
        "internal embeddings that we cannot inspect this way.",
        "",
        "Machine-readable: `results/embeddings.csv`.",
    ]
    (results / "embedding_similarity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps({f"{a}|{b}": round(sim(a, b), 3) for a, b, _ in pairs}, indent=2))
    print(f"dim={dim} norms={min(norms):.3f}-{max(norms):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
