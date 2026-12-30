"""Task B support — controlled generation comparisons.

Six small experiments, all on the same local model, all with fixed seeds where
the setting allows it:

1. temperature sweep (0.0 → 1.3)
2. determinism at temperature 0 (5 identical requests)
3. seed control at temperature 0.9 (two seeds, two samples each)
4. top-p at temperature 0.9
5. max_tokens as a hard truncation
6. stop sequences, and Qwen3 thinking mode on/off

The output is evidence, not advice: every response is stored verbatim in
``results/generation_controls.md`` and the numbers in
``results/generation_controls.csv``.
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_lab.wrapper import InferenceWrapper, Run  # noqa: E402

RESULTS = ROOT / "results"
PROMPT = "Name three short reasons a startup should use a managed database. Use three bullet points."
SHORT_PROMPT = "Write one sentence explaining why LLM inference is expensive."

rows: list[dict[str, object]] = []


def call(wrapper: InferenceWrapper, experiment: str, prompt: str, **params) -> Run:
    run = wrapper.generate(prompt, **params)
    rows.append(
        {
            "experiment": experiment,
            "temperature": run.params.temperature,
            "top_p": run.params.top_p,
            "seed": run.params.seed,
            "max_tokens": run.params.max_tokens,
            "stop": "|".join(run.params.stop),
            "think": run.params.think,
            "prompt_tokens": run.prompt_tokens,
            "completion_tokens": run.completion_tokens,
            "finish_reason": run.result.finish_reason,
            "latency_s": round(run.latency_s, 3),
            "tokens_per_s": round(run.result.tokens_per_s or 0, 2),
            "output": run.text.replace("\r", " "),
        }
    )
    return run


def jaccard(a: str, b: str) -> float:
    left = {word.strip(".,;:!?()[]\"'").lower() for word in a.split()}
    right = {word.strip(".,;:!?()[]\"'").lower() for word in b.split()}
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def mean_pairwise(outputs: list[str]) -> float:
    scores = [jaccard(a, b) for i, a in enumerate(outputs) for b in outputs[i + 1 :]]
    return statistics.mean(scores) if scores else 1.0


def fence(text: str) -> list[str]:
    return ["```text", text.strip() if text.strip() else "<empty>", "```"]


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    wrapper = InferenceWrapper()
    settings = wrapper.settings
    print(f"model={settings.model} backend={settings.backend}")

    # 1. temperature sweep ---------------------------------------------------
    print("1/6 temperature sweep")
    sweep = []
    for temperature in (0.0, 0.5, 0.9, 1.3):
        run = call(wrapper, "temperature-sweep", PROMPT, temperature=temperature, max_tokens=120, seed=42)
        sweep.append((temperature, run))
    sweep_similarity = {
        temperature: mean_pairwise([run.text for other, run in sweep if other <= temperature])
        for temperature, _ in sweep
    }

    # 2. determinism ---------------------------------------------------------
    print("2/6 determinism at temperature 0")
    deterministic_runs = [call(wrapper, "determinism", SHORT_PROMPT, temperature=0.0, max_tokens=60, seed=42) for _ in range(5)]
    identical = len({run.text for run in deterministic_runs}) == 1

    # 3. seed control at temperature 0.9 ------------------------------------
    print("3/6 seed control")
    seed_runs: dict[int, list[Run]] = {}
    for seed in (42, 7):
        seed_runs[seed] = [
            call(wrapper, "seed-control", SHORT_PROMPT, temperature=0.9, max_tokens=60, seed=seed) for _ in range(2)
        ]

    # 4. top-p ---------------------------------------------------------------
    print("4/6 top-p")
    top_p_runs: dict[float, list[Run]] = {}
    for top_p in (0.1, 0.5, 1.0):
        top_p_runs[top_p] = [
            call(wrapper, "top-p", PROMPT, temperature=0.9, top_p=top_p, max_tokens=120, seed=42) for _ in range(2)
        ]

    # 5. max_tokens ----------------------------------------------------------
    print("5/6 max_tokens truncation")
    short = call(wrapper, "max-tokens", PROMPT, temperature=0.0, max_tokens=12, seed=42)
    long = call(wrapper, "max-tokens", PROMPT, temperature=0.0, max_tokens=120, seed=42)

    # 6. stop sequences + thinking ------------------------------------------
    print("6/6 stop sequences and thinking mode")
    stop_prompt = "Write two short paragraphs about why caching helps an API. Separate them with a blank line."
    no_stop = call(wrapper, "stop-sequences", stop_prompt, temperature=0.0, max_tokens=160, seed=42)
    with_stop = call(wrapper, "stop-sequences", stop_prompt, temperature=0.0, max_tokens=160, seed=42, stop=("\n\n",))

    think_prompt = "A ticket says the VPN drops every hour. Give one likely cause and one check to run."
    no_think = call(wrapper, "thinking", think_prompt, temperature=0.0, max_tokens=120, seed=42, think=False)
    with_think = call(wrapper, "thinking", think_prompt, temperature=0.0, max_tokens=200, seed=42, think=True)

    # ------------------------------------------------------------- files
    with (RESULTS / "generation_controls.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    latencies = [float(row["latency_s"]) for row in rows]
    tokens_per_s = [float(row["tokens_per_s"]) for row in rows if float(row["tokens_per_s"]) > 0]

    lines: list[str] = []
    add = lines.append
    add("# Controlled generation — what each setting actually does")
    add("")
    add(f"Model `{settings.model}` (Ollama, `think=false` unless stated), {len(rows)} calls, local machine. "
        f"Median latency {statistics.median(latencies):.1f} s, median decode {statistics.median(tokens_per_s):.1f} tokens/s.")
    add("")
    add("Every response below is verbatim. The prompts and seeds are in `scripts/controlled_generation.py`.")
    add("")

    add("## 1. Temperature (seed fixed at 42)")
    add("")
    add(f"Prompt: _{PROMPT}_")
    add("")
    add("| temperature | tokens | latency | mean Jaccard vs cooler runs | output |")
    add("|---|---|---|---|---|")
    for temperature, run in sweep:
        preview = run.text.strip().replace("\n", " ")[:90]
        add(
            f"| {temperature} | {run.completion_tokens} | {run.latency_s:.1f} s | "
            f"{sweep_similarity[temperature]:.2f} | {preview}… |"
        )
    add("")
    add("Full outputs:")
    add("")
    for temperature, run in sweep:
        add(f"**temperature = {temperature}**")
        add("")
        lines.extend(fence(run.text))
        add("")
    add(
        "Reading: temperature 0 is the arg-max path, so the three bullets are the model's safest guess. "
        "Higher values flatten the distribution and the wording, ordering and sometimes the content change. "
        "The task ('three reasons') survives; the specific reasons do not. For a support bot that must be "
        "consistent, that is the difference between a product and a slot machine."
    )
    add("")

    add("## 2. Determinism at temperature 0 (5 identical requests, seed 42)")
    add("")
    add(f"Byte-identical outputs: **{'yes' if identical else 'no'}**; distinct outputs: {len({run.text for run in deterministic_runs})}.")
    add("")
    for index, run in enumerate(deterministic_runs, start=1):
        add(f"- run {index} ({run.completion_tokens} tok, {run.latency_s:.1f} s): {run.text.strip()!r}")
    add("")
    add(
        "This is *observed* determinism on this machine, not a guarantee. Sampling is only one source of "
        "variance: GPU/CPU reduction order, batching, thread count and the server version can all change "
        "the logits. Temperature 0 removes the dice, not the hardware. Any product that needs exact repeats "
        "must cache the response, not re-ask the model."
    )
    add("")

    add("## 3. Seed control at temperature 0.9")
    add("")
    add("| seed | sample | tokens | output |")
    add("|---|---|---|---|")
    for seed, runs in seed_runs.items():
        for index, run in enumerate(runs, start=1):
            add(f"| {seed} | {index} | {run.completion_tokens} | {run.text.strip()[:110]!r} |")
    add("")
    same_seed_identical = len({run.text for run in seed_runs[42]}) == 1
    add(
        f"Same seed, same output: **{'yes' if same_seed_identical else 'no'}**. Different seed, different output: "
        f"**{'yes' if seed_runs[42][0].text != seed_runs[7][0].text else 'no'}**. The seed fixes the random "
        "stream; it does not make a sampled response *correct*, and it is backend-specific (Ollama's seed is "
        "not portable to another server)."
    )
    add("")

    add("## 4. Top-p at temperature 0.9")
    add("")
    add("| top_p | distinct outputs (of 2) | mean pairwise Jaccard | tokens |")
    add("|---|---|---|---|")
    for top_p, runs in top_p_runs.items():
        add(
            f"| {top_p} | {len({run.text for run in runs})} | {mean_pairwise([run.text for run in runs]):.2f} | "
            f"{', '.join(str(run.completion_tokens) for run in runs)} |"
        )
    add("")
    add("First output at each top-p:")
    add("")
    for top_p, runs in top_p_runs.items():
        add(f"**top_p = {top_p}**")
        add("")
        lines.extend(fence(runs[0].text))
        add("")
    add(
        "Top-p truncates the candidate set before sampling. At 0.1 only the most probable tokens survive, "
        "so temperature has little left to randomise; at 1.0 the long tail is available and the three "
        "reasons start to drift. Temperature and top-p are not independent knobs: raising one while "
        "lowering the other can leave the output roughly as random as before."
    )
    add("")

    add("## 5. max_tokens is a hard truncation, not a request")
    add("")
    add("| max_tokens | completion tokens | finish_reason | output |")
    add("|---|---|---|---|")
    for run in (short, long):
        add(f"| {run.params.max_tokens} | {run.completion_tokens} | `{run.result.finish_reason}` | {run.text.strip()[:120]!r} |")
    add("")
    add(
        f"With `max_tokens=12` the answer stops mid-list (`finish_reason={short.result.finish_reason!r}`); "
        "a caller that ignores `finish_reason` will show a cut-off answer as if it were complete. "
        "The parameter caps the completion, it does not ask the model to be brief — a prompt-level "
        "instruction does that."
    )
    add("")

    add("## 6. Stop sequences and thinking mode")
    add("")
    add("| setting | completion tokens | finish_reason | chars |")
    add("|---|---|---|---|")
    for label, run in (("no stop", no_stop), ("stop='\\n\\n'", with_stop)):
        add(f"| {label} | {run.completion_tokens} | `{run.result.finish_reason}` | {len(run.text)} |")
    add("")
    add("With stop:")
    add("")
    lines.extend(fence(with_stop.text))
    add("")
    add(
        "The stop sequence ends generation at the first blank line, which is how a two-paragraph request "
        "becomes one paragraph. It is a literal string match, so `\\n\\n` will also fire inside code blocks "
        "or markdown tables. Stopping is cheap (fewer tokens) and lossy (the rest is never generated)."
    )
    add("")
    add("### Thinking on vs off (Qwen3)")
    add("")
    add("| mode | completion tokens | latency | thinking chars | output |")
    add("|---|---|---|---|---|")
    for label, run in (("think=false", no_think), ("think=true", with_think)):
        add(
            f"| {label} | {run.completion_tokens} | {run.latency_s:.1f} s | {run.result.meta.get('thinking_chars', 0)} | "
            f"{run.text.strip()[:100]!r} |"
        )
    add("")
    add(
        "Thinking mode spends extra tokens on a reasoning trace before the answer. It is not free: latency "
        "grows roughly with the trace, the trace counts against `max_tokens`, and a truncated trace can "
        "produce an empty final answer. For a latency-sensitive endpoint it is a deliberate trade, not a "
        "free quality upgrade."
    )
    add("")

    add("## What these experiments do not show")
    add("")
    add("- They do not rank models: one 8B model on one machine.")
    add("- They do not prove temperature 0 is reproducible on another backend or after an upgrade.")
    add("- They do not measure answer *quality*; that is Task C, with a frozen set and mechanical scorers.")
    add("")

    (RESULTS / "generation_controls.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RESULTS / 'generation_controls.md'} ({len(rows)} calls)")
    wrapper.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
