"""CLI: run the frozen evaluation set against the configured model."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.evaluate import CONFIG_PLAN, SAMPLES_PER_CASE, run_evaluation  # noqa: E402
from llm_lab.evalset import load_cases, load_contexts  # noqa: E402
from llm_lab.wrapper import InferenceWrapper  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=SAMPLES_PER_CASE, help="samples per case per config")
    parser.add_argument("--configs", default=",".join(CONFIG_PLAN), help="comma-separated config names")
    parser.add_argument("--out", default="results", help="output directory")
    args = parser.parse_args()

    configs = {name: CONFIG_PLAN[name] for name in args.configs.split(",") if name in CONFIG_PLAN}
    if not configs:
        parser.error(f"no valid config in {args.configs!r}; choose from {list(CONFIG_PLAN)}")

    wrapper = InferenceWrapper()
    print(f"model={wrapper.settings.model} backend={wrapper.settings.backend} log={wrapper.log_path}")

    cases = load_cases()
    contexts = load_contexts()
    out_dir = ROOT / args.out

    rows = run_evaluation(wrapper, cases, contexts, out_dir, configs=configs, samples=args.samples)
    passed = sum(row.passed for row in rows)
    print(f"\n{passed}/{len(rows)} samples passed; report at {out_dir / 'eval_summary.md'}")
    wrapper.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
