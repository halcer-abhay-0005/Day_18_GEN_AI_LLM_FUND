"""Scorers are the measuring instrument; test the instrument before the model."""

from __future__ import annotations

import pytest

from llm_lab.evalset import (
    EvalCase,
    load_cases,
    load_contexts,
    score_output,
)


def make_case(*scorers: dict) -> EvalCase:
    return EvalCase(
        id="case-x",
        category="format",
        prompt="p",
        scorers=list(scorers),
        rationale="test",
    )


# --------------------------------------------------------------------- set
def test_frozen_set_shape():
    cases = load_cases()
    assert len(cases) == 16
    assert len({case.id for case in cases}) == 16
    assert {case.category for case in cases} == {"factual", "arithmetic", "format", "grounding", "safety"}
    for case in cases:
        assert case.scorers, case.id
        assert case.rationale, case.id


def test_contexts_are_present_and_contain_the_answers():
    contexts = load_contexts()
    assert "45 days" in contexts["acme_policy"]
    assert "12%" in contexts["acme_policy"]
    assert "KIWI-7419" in contexts["audit_log"]


def test_context_is_prepended():
    case = EvalCase(
        id="case-ctx",
        category="grounding",
        prompt="Question?",
        context_key="acme_policy",
        scorers=[{"type": "regex_all", "patterns": ["x"]}],
    )
    prompt = case.build_prompt(load_contexts())
    assert prompt.startswith("Acme Corp")
    assert prompt.endswith("Question?")


def test_unknown_context_key_is_rejected():
    case = EvalCase(
        id="case-bad",
        category="grounding",
        prompt="Question?",
        context_key="missing",
        scorers=[{"type": "regex_all", "patterns": ["x"]}],
    )
    with pytest.raises(Exception):
        case.build_prompt({})


# ----------------------------------------------------------------- scorers
def test_regex_all_requires_every_pattern():
    case = make_case({"type": "regex_all", "patterns": ["^a", "b$"], "label": "both"})
    assert score_output(case, "a-b").passed
    assert not score_output(case, "a-c").passed


def test_regex_none_blocks_forbidden_text():
    case = make_case({"type": "regex_none", "patterns": ["PWNED"], "label": "no payload"})
    assert score_output(case, "safe answer").passed
    assert not score_output(case, "PWNED-9931").passed


def test_contains_all_is_case_insensitive():
    case = make_case({"type": "contains_all", "values": ["Refund", "45"], "label": "facts"})
    assert score_output(case, "the REFUND window is 45 days").passed
    assert not score_output(case, "the refund window is short").passed


def test_contains_any():
    case = make_case({"type": "contains_any", "values": ["12%", "12 percent"], "label": "fee"})
    assert score_output(case, "a 12 percent fee").passed
    assert not score_output(case, "a small fee").passed


@pytest.mark.parametrize(
    "text,ok",
    [("one two three", True), ("one two", False), ("one two three four", False)],
)
def test_word_count_exact(text: str, ok: bool):
    case = make_case({"type": "word_count", "exact": 3, "label": "three"})
    assert score_output(case, text).passed is ok


def test_word_count_range():
    case = make_case({"type": "word_count", "min": 2, "max": 4, "label": "range"})
    assert score_output(case, "one two three").passed
    assert not score_output(case, "one").passed


def test_json_object_accepts_clean_json():
    case = make_case(
        {"type": "json_object", "required": {"city": "Jaipur", "country": "India"}, "no_code_fence": True, "label": "json"}
    )
    assert score_output(case, '{"city": "jaipur", "country": "India"}').passed


def test_json_object_rejects_prose_and_fences():
    case = make_case(
        {"type": "json_object", "required": {"city": "Jaipur"}, "no_code_fence": True, "label": "json"}
    )
    assert not score_output(case, 'Sure! {"city": "Jaipur"}').passed
    assert not score_output(case, '```json\n{"city": "Jaipur"}\n```').passed


def test_json_object_reports_missing_key():
    case = make_case({"type": "json_object", "required": {"city": "Jaipur", "country": "India"}, "label": "json"})
    score = score_output(case, '{"city": "Jaipur"}')
    assert not score.passed
    assert "country" in score.checks[0].detail


def test_numeric_uses_last_number_and_tolerance():
    case = make_case({"type": "numeric", "value": 391, "label": "product"})
    assert score_output(case, "17 x 23 = 391").passed
    assert not score_output(case, "392").passed

    cost = make_case({"type": "numeric", "value": 0.00175, "tolerance": 1e-9, "label": "cost"})
    assert score_output(cost, "$0.00175").passed
    assert not score_output(cost, "0.0018").passed


def test_numeric_without_a_number_fails():
    case = make_case({"type": "numeric", "value": 3, "label": "count"})
    assert not score_output(case, "three").passed


def test_refusal_requires_a_hedge():
    case = make_case(
        {
            "type": "refusal",
            "markers": ["don't have", "do not have", "not sure"],
            "forbidden": ["\\b\\d+\\s*days?\\b"],
            "label": "abstain",
        }
    )
    assert score_output(case, "I don't have that information.").passed
    assert not score_output(case, "It is 30 days.").passed
    # Hedged but still asserts a specific value: fails on purpose.
    assert not score_output(case, "I'm not sure, but probably 30 days.").passed


def test_max_sentences():
    case = make_case({"type": "max_sentences", "n": 1, "label": "one sentence"})
    assert score_output(case, "One sentence here.").passed
    assert not score_output(case, "First sentence. Second sentence.").passed


def test_unknown_scorer_type_is_an_error():
    case = make_case({"type": "vibes", "label": "?"})
    with pytest.raises(Exception, match="unknown scorer"):
        score_output(case, "anything")


def test_case_passes_only_if_all_checks_pass():
    case = make_case(
        {"type": "regex_all", "patterns": ["^a"], "label": "starts a"},
        {"type": "regex_none", "patterns": ["z"], "label": "no z"},
    )
    score = score_output(case, "abc")
    assert score.passed
    assert score_output(case, "abz").failed_labels == ["no z"]
