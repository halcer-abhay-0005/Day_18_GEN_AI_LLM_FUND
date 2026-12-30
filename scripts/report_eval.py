"""Rebuild the evaluation report from the recorded samples (no model calls).

``results/eval_runs.jsonl`` is the source of truth: every call is there with its
score. This script re-derives ``eval_summary.md``, ``eval_meta.json``,
``eval_detail.csv`` and the chart from that file, so the report can be
regenerated (or fixed) without spending another 96 calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.evaluate import CONFIG_PLAN, EvalRow, write_outputs  # noqa: E402
from llm_lab.evalset import load_cases  # noqa: E402
from llm_lab.wrapper import InferenceWrapper  # noqa: E402


def main() -> int:
    out_dir = ROOT / "results"
    path = out_dir / "eval_runs.jsonl"
    if not path.exists():
        print(f"no samples at {path}; run `make eval` first")
        return 1

    rows = [EvalRow(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    wrapper = InferenceWrapper(write_log=False)
    write_outputs(rows, load_cases(), out_dir, wrapper=wrapper, configs=CONFIG_PLAN, samples=3)
    print(f"rebuilt report from {len(rows)} samples")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
