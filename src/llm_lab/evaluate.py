"""Run the frozen evaluation set and write every sample to disk.

Plan (pre-registered in ``docs/eval_protocol.md``):

* 16 cases × 2 configurations × 3 samples = 96 calls.
* ``greedy``  = temperature 0.0, top_p 1.0, seed 42
* ``sampled`` = temperature 0.7, top_p 0.9, seed 42

All 96 rows are written to ``results/eval_runs.jsonl`` before aggregation.
The report quotes failures verbatim and states the counts, so a reader can
check that nothing was dropped.
"""

from __future__ import annotations

import csv
import json
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]

from llm_lab.evalset import CATEGORIES, EvalCase, score_output  # noqa: E402
from llm_lab.wrapper import InferenceWrapper  # noqa: E402

CONFIG_PLAN: dict[str, dict[str, Any]] = {
    "greedy": {"temperature": 0.0, "top_p": 1.0, "seed": 42},
    "sampled": {"temperature": 0.7, "top_p": 0.9, "seed": 42},
}
SAMPLES_PER_CASE = 3
DEFAULT_MAX_TOKENS = 180
NUM_CTX = 4096


@dataclass
class EvalRow:
    case_id: str
    category: str
    config: str
    sample: int
    passed: bool
    failed_checks: list[str]
    output: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str
    latency_s: float
    run_id: str
    temperature: float
    top_p: float
    seed: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return None


def run_evaluation(
    wrapper: InferenceWrapper,
    cases: list[EvalCase],
    contexts: dict[str, str],
    out_dir: Path,
    *,
    configs: dict[str, dict[str, Any]] = CONFIG_PLAN,
    samples: int = SAMPLES_PER_CASE,
    progress: bool = True,
) -> list[EvalRow]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "eval_runs.jsonl"
    jsonl_path.write_text("", encoding="utf-8")

    rows: list[EvalRow] = []
    total = len(cases) * len(configs) * samples
    done = 0

    for config_name, config in configs.items():
        for case in cases:
            prompt = case.build_prompt(contexts)
            for sample_index in range(samples):
                overrides = {
                    **config,
                    "max_tokens": case.max_tokens or DEFAULT_MAX_TOKENS,
                    "num_ctx": NUM_CTX,
                }
                run = wrapper.generate(prompt, system=case.system, **overrides)
                score = score_output(case, run.text)
                row = EvalRow(
                    case_id=case.id,
                    category=case.category,
                    config=config_name,
                    sample=sample_index,
                    passed=score.passed,
                    failed_checks=score.failed_labels,
                    output=run.text,
                    prompt_tokens=run.prompt_tokens,
                    completion_tokens=run.completion_tokens,
                    finish_reason=run.result.finish_reason,
                    latency_s=round(run.latency_s, 3),
                    run_id=run.record["run_id"],
                    temperature=float(config["temperature"]),
                    top_p=float(config["top_p"]),
                    seed=int(config["seed"]),
                )
                rows.append(row)
                with jsonl_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row.as_dict(), ensure_ascii=False) + "\n")
                done += 1
                if progress:
                    status = "PASS" if row.passed else "FAIL"
                    print(
                        f"[{done:3d}/{total}] {config_name:8s} {case.id:26s} "
                        f"{status} {row.completion_tokens:3d} tok {row.latency_s:5.1f}s",
                        flush=True,
                    )

    write_outputs(rows, cases, out_dir, wrapper=wrapper, configs=configs, samples=samples)
    return rows


# ---------------------------------------------------------------------------
# Aggregation and files
# ---------------------------------------------------------------------------
def _stats(rows: Iterable[EvalRow]) -> dict[str, Any]:
    rows = list(rows)
    if not rows:
        return {"n": 0, "sample_pass_rate": 0.0, "strict_case_pass_rate": 0.0, "any_case_pass_rate": 0.0}
    by_case: dict[str, list[bool]] = {}
    for row in rows:
        by_case.setdefault(row.case_id, []).append(row.passed)
    strict = sum(1 for passes in by_case.values() if all(passes)) / len(by_case)
    any_pass = sum(1 for passes in by_case.values() if any(passes)) / len(by_case)
    return {
        "n": len(rows),
        "sample_pass_rate": sum(row.passed for row in rows) / len(rows),
        "strict_case_pass_rate": strict,
        "any_case_pass_rate": any_pass,
        "cases": len(by_case),
    }


def _fmt(value: float) -> str:
    return f"{value * 100:.0f}%"


def write_outputs(
    rows: list[EvalRow],
    cases: list[EvalCase],
    out_dir: Path,
    *,
    wrapper: InferenceWrapper,
    configs: dict[str, dict[str, Any]],
    samples: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cases_by_id = {case.id: case for case in cases}

    # Full CSV, one row per sample. Output text kept intact (quoted CSV).
    with (out_dir / "eval_detail.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "case_id",
                "category",
                "config",
                "sample",
                "passed",
                "failed_checks",
                "completion_tokens",
                "latency_s",
                "finish_reason",
                "output",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.case_id,
                    row.category,
                    row.config,
                    row.sample,
                    int(row.passed),
                    "; ".join(row.failed_checks),
                    row.completion_tokens,
                    row.latency_s,
                    row.finish_reason,
                    row.output.replace("\r", " "),
                ]
            )

    # Per-case matrix.
    matrix: dict[str, dict[str, list[bool]]] = {}
    for row in rows:
        matrix.setdefault(row.case_id, {}).setdefault(row.config, []).append(row.passed)

    overall = _stats(rows)
    by_config = {name: _stats([r for r in rows if r.config == name]) for name in configs}
    by_category = {
        category: {name: _stats([r for r in rows if r.category == category and r.config == name]) for name in configs}
        for category in CATEGORIES
    }

    # Latency / throughput.
    latencies = [row.latency_s for row in rows]
    tok_per_s = [
        row.completion_tokens / row.latency_s for row in rows if row.latency_s > 0 and row.completion_tokens > 0
    ]

    failures = [row for row in rows if not row.passed]

    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "model": wrapper.settings.model,
        "backend": wrapper.settings.backend,
        "base_url": wrapper.settings.base_url,
        "tokenizer": "Qwen3 BPE (tokenizer.json, 151669 ids; embedding matrix 151936 rows)",
        "configs": configs,
        "samples_per_case": samples,
        "cases": len(cases),
        "calls": len(rows),
        "num_ctx": NUM_CTX,
        "default_max_tokens": DEFAULT_MAX_TOKENS,
        "eval_set_sha256": _sha256((ROOT / "data" / "eval_set.json")),
        "contexts_sha256": _sha256((ROOT / "data" / "eval_contexts.json")),
        "overall": overall,
        "by_config": by_config,
        "by_category": by_category,
        "latency_s": {
            "median": round(statistics.median(latencies), 3),
            "p90": round(sorted(latencies)[int(0.9 * (len(latencies) - 1))], 3),
            "max": round(max(latencies), 3),
        },
        "tokens_per_s_median": round(statistics.median(tok_per_s), 2) if tok_per_s else None,
        "failures": len(failures),
    }
    (out_dir / "eval_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    lines: list[str] = []
    add = lines.append
    add("# Evaluation results — Qwen3-8B (Ollama), frozen Day 18 set")
    add("")
    add(f"- Generated: {meta['generated_at']}")
    add(f"- Model: `{meta['model']}` via `{meta['backend']}` at `{meta['base_url']}`")
    add(f"- Tokenizer: {meta['tokenizer']}")
    add(f"- Eval set SHA-256: `{meta['eval_set_sha256'][:16]}…` (frozen before the first call)")
    add(f"- Calls: **{len(rows)}** = {len(cases)} cases × {len(configs)} configs × {samples} samples")
    add(f"- Failures recorded: **{len(failures)}** of {len(rows)} (all listed below, none removed)")
    add("")
    add("## Headline numbers")
    add("")
    add("| config | temperature | top_p | samples | sample pass rate | strict case pass rate | any-sample pass rate |")
    add("|---|---|---|---|---|---|---|")
    for name, stats in by_config.items():
        add(
            f"| {name} | {configs[name]['temperature']} | {configs[name]['top_p']} | {stats['n']} | "
            f"{_fmt(stats['sample_pass_rate'])} | {_fmt(stats['strict_case_pass_rate'])} | "
            f"{_fmt(stats['any_case_pass_rate'])} |"
        )
    add(
        f"| **all** | — | — | {overall['n']} | {_fmt(overall['sample_pass_rate'])} | "
        f"{_fmt(overall['strict_case_pass_rate'])} | {_fmt(overall['any_case_pass_rate'])} |"
    )
    add("")
    add(
        "Strict = a case passes only if **all three** samples pass. Any-sample = at least one pass. "
        "Both are reported because quoting only the generous one would be cherry-picking."
    )
    add("")
    add("## Pass rate by category")
    add("")
    header = "| category | cases | " + " | ".join(f"{name} (sample / strict)" for name in configs) + " |"
    add(header)
    add("|---|---|" + "---|" * len(configs))
    for category in CATEGORIES:
        case_count = sum(1 for case in cases if case.category == category)
        cells = []
        for name in configs:
            stats = by_category[category][name]
            cells.append(f"{_fmt(stats['sample_pass_rate'])} / {_fmt(stats['strict_case_pass_rate'])}")
        add(f"| {category} | {case_count} | " + " | ".join(cells) + " |")
    add("")
    add("## Per-case matrix (passes out of 3)")
    add("")
    add("| case | category | " + " | ".join(configs) + " |")
    add("|---|---|" + "---|" * len(configs))
    for case in cases:
        cells = []
        for name in configs:
            passes = matrix.get(case.id, {}).get(name, [])
            cells.append(f"{sum(passes)}/{len(passes)}" if passes else "—")
        add(f"| `{case.id}` | {case.category} | " + " | ".join(cells) + " |")
    add("")
    add("## Failure gallery (every failing sample, verbatim)")
    add("")
    if not failures:
        add("No failures: every sample passed every check.")
    for row in failures:
        case = cases_by_id[row.case_id]
        add(f"### `{row.case_id}` · {row.config} · sample {row.sample}")
        add("")
        add(f"- Failed checks: {', '.join(row.failed_checks) or 'n/a'}")
        add(f"- Why this case exists: {case.rationale}")
        add("- Output:")
        add("")
        add("```text")
        add(row.output.strip() if row.output.strip() else "<empty output>")
        add("```")
        add("")
    add("## Cost and latency")
    add("")
    add(f"- Median latency: {meta['latency_s']['median']} s, p90 {meta['latency_s']['p90']} s, max {meta['latency_s']['max']} s")
    add(f"- Median throughput: {meta['tokens_per_s_median']} tokens/s (decode phase, local GPU/CPU)")
    price_in, price_out = wrapper.settings.price_table
    add(f"- Price table: ${price_in}/1M input, ${price_out}/1M output → **total cost ${0.0:.2f}** for a local model")
    add("- Hosted cost for the same 96 calls can be computed from `results/runs.jsonl` token counts.")
    add("")
    add("## Notes on honesty of this table")
    add("")
    add("- The set, prompts and scorers were committed before the first call; the SHA-256 above is of that file.")
    add("- Every sample is in `results/eval_runs.jsonl`; the CSV is the same data, one row per call.")
    add("- Failures are quoted in full, including boring ones. No prompt was re-worded after seeing output.")
    add("- The strict and any-sample rates are both shown so a single lucky sample cannot masquerade as reliability.")
    (out_dir / "eval_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    _plot(by_category, by_config, configs, out_dir / "eval_by_category.png")


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else ""


def _plot(by_category, by_config, configs, path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:  # pragma: no cover
        return

    labels = list(CATEGORIES) + ["all"]
    values = {name: [] for name in configs}
    for category in CATEGORIES:
        for name in configs:
            values[name].append(by_category[category][name]["sample_pass_rate"])
    for name in configs:
        values[name].append(by_config[name]["sample_pass_rate"])

    x = np.arange(len(labels))
    width = 0.8 / len(configs)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for index, name in enumerate(configs):
        bars = ax.bar(x + index * width - 0.4 + width / 2, values[name], width, label=name)
        for bar, value in zip(bars, values[name]):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.0%}", ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("sample pass rate")
    ax.set_title("Qwen3-8B on the frozen Day 18 set (96 samples)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
