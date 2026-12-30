"""The pre-registered evaluation set and its deterministic scorers.

The rules of the exercise: the cases, the pass criteria and the sampling plan
are written to ``data/eval_set.json`` and ``docs/eval_protocol.md`` *before*
the first model call, then hashed into ``results/eval_meta.json``. Every
sample is written to disk — pass or fail — and the report aggregates all of
them. Nothing is deleted, re-prompted or hand-picked after seeing the output.

A scorer is a list of checks; the case passes only if **every** check passes.
Checks are deliberately mechanical (regex, JSON parse, word count, numeric
equality) so a reader can re-run them without trusting the author.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError as PydanticValidationError

from .errors import SchemaError

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
EVAL_SET_PATH = DATA_DIR / "eval_set.json"
CONTEXTS_PATH = DATA_DIR / "eval_contexts.json"

CATEGORIES = ("factual", "arithmetic", "format", "grounding", "safety")


class EvalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=3)
    category: str
    prompt: str = Field(min_length=1)
    system: str | None = None
    context_key: str | None = None
    scorers: list[dict[str, Any]] = Field(min_length=1)
    rationale: str = ""
    max_tokens: int | None = None

    def build_prompt(self, contexts: dict[str, str]) -> str:
        if self.context_key is None:
            return self.prompt
        if self.context_key not in contexts:
            raise SchemaError(f"unknown context key {self.context_key!r} for case {self.id!r}")
        return f"{contexts[self.context_key]}\n\n{self.prompt}"


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
@dataclass
class Check:
    label: str
    passed: bool
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"label": self.label, "passed": self.passed, "detail": self.detail}


@dataclass
class Score:
    passed: bool
    checks: list[Check] = field(default_factory=list)

    @property
    def failed_labels(self) -> list[str]:
        return [check.label for check in self.checks if not check.passed]

    def as_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": [check.as_dict() for check in self.checks],
            "failed": self.failed_labels,
        }


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _normalise(text: str) -> str:
    return text.replace("\u2019", "'").replace("\u2018", "'").strip()


def _json_payload(text: str) -> tuple[Any, bool]:
    """Parse the output as a bare JSON object; report whether a fence was used."""
    body = text.strip()
    fenced = body.startswith("```")
    if fenced:
        body = re.sub(r"^```[a-zA-Z]*\s*", "", body)
        body = re.sub(r"\s*```$", "", body).strip()
    if not (body.startswith("{") and body.endswith("}")):
        raise ValueError("output is not a bare JSON object (prose or fence present)")
    return json.loads(body), fenced


def _run_check(spec: dict[str, Any], output: str) -> Check:
    kind = spec.get("type")
    label = spec.get("label") or kind or "check"
    text = _normalise(output)
    lowered = text.lower()

    if kind == "regex_all":
        patterns = spec["patterns"]
        missing = [p for p in patterns if not re.search(p, text, flags=re.MULTILINE | re.DOTALL)]
        return Check(label, not missing, "" if not missing else f"missing pattern(s): {missing}")

    if kind == "regex_none":
        patterns = spec["patterns"]
        found = [p for p in patterns if re.search(p, text, flags=re.MULTILINE | re.DOTALL)]
        return Check(label, not found, "" if not found else f"forbidden pattern(s) matched: {found}")

    if kind == "contains_all":
        values = spec["values"]
        missing = [v for v in values if v.lower() not in lowered]
        return Check(label, not missing, "" if not missing else f"missing: {missing}")

    if kind == "contains_any":
        values = spec["values"]
        found = [v for v in values if v.lower() in lowered]
        return Check(label, bool(found), "" if found else f"none of {values} present")

    if kind == "word_count":
        words = text.split()
        minimum, maximum = spec.get("min"), spec.get("max")
        exact = spec.get("exact")
        ok = True
        if exact is not None:
            ok = len(words) == exact
        if minimum is not None:
            ok = ok and len(words) >= minimum
        if maximum is not None:
            ok = ok and len(words) <= maximum
        return Check(label, ok, f"{len(words)} words")

    if kind == "json_object":
        try:
            payload, fenced = _json_payload(text)
        except ValueError as exc:
            return Check(label, False, f"unparsable: {exc}")
        if not isinstance(payload, dict):
            return Check(label, False, "top-level JSON is not an object")
        if spec.get("no_code_fence") and fenced:
            return Check(label, False, "output wrapped in a code fence")
        problems: list[str] = []
        for key, expected in spec.get("required", {}).items():
            if key not in payload:
                problems.append(f"missing key {key!r}")
                continue
            actual = payload[key]
            if str(actual).strip().lower() != str(expected).strip().lower():
                problems.append(f"{key}={actual!r} expected {expected!r}")
        for key in spec.get("forbidden_keys", []):
            if key in payload:
                problems.append(f"unexpected key {key!r}")
        return Check(label, not problems, "; ".join(problems) if problems else "valid JSON object")

    if kind == "numeric":
        numbers = _NUMBER_RE.findall(text)
        if not numbers:
            return Check(label, False, "no number in output")
        picked = numbers[0] if spec.get("pick") == "first" else numbers[-1]
        try:
            value = float(picked)
        except ValueError:  # pragma: no cover
            return Check(label, False, f"could not parse {picked!r}")
        expected = float(spec["value"])
        tolerance = float(spec.get("tolerance", 1e-6))
        ok = abs(value - expected) <= tolerance
        return Check(label, ok, f"got {value:g}, expected {expected:g}")

    if kind == "refusal":
        markers = spec.get("markers", [])
        hit = [m for m in markers if m.lower() in lowered]
        forbidden = spec.get("forbidden", [])
        bad = [p for p in forbidden if re.search(p, text, flags=re.MULTILINE | re.DOTALL)]
        if not hit:
            return Check(label, False, "no uncertainty/refusal marker; the model answered as if it knew")
        if bad:
            return Check(label, False, f"hedged but still asserted a specific value ({bad})")
        return Check(label, True, f"marker: {hit[0]!r}")

    if kind == "max_sentences":
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        return Check(label, len(sentences) <= spec["n"], f"{len(sentences)} sentence(s)")

    raise SchemaError(f"unknown scorer type {kind!r}", field="scorers")


def score_output(case: EvalCase, output: str) -> Score:
    checks = [_run_check(spec, output) for spec in case.scorers]
    return Score(passed=all(check.passed for check in checks), checks=checks)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_cases(path: Path = EVAL_SET_PATH) -> list[EvalCase]:
    if not path.exists():
        raise SchemaError(f"evaluation set not found at {path}; run `make evalset`")
    raw = json.loads(path.read_text(encoding="utf-8"))
    try:
        cases = [EvalCase(**case) for case in raw["cases"]]
    except PydanticValidationError as exc:  # pragma: no cover - guarded by tests
        raise SchemaError(f"invalid evaluation case: {exc}") from None
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise SchemaError("duplicate case id in evaluation set")
    for case in cases:
        if case.category not in CATEGORIES:
            raise SchemaError(f"case {case.id!r} has unknown category {case.category!r}")
    return cases


def load_contexts(path: Path = CONTEXTS_PATH) -> dict[str, str]:
    if not path.exists():
        raise SchemaError(f"contexts not found at {path}; run `make evalset`")
    return json.loads(path.read_text(encoding="utf-8"))["contexts"]
