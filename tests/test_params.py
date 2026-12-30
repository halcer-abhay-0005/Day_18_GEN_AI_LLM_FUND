"""Generation parameter validation: the API's 400 boundary."""

from __future__ import annotations

import pytest

from llm_lab.errors import SchemaError
from llm_lab.params import GenerationParams, build_params

DEFAULTS = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 64, "seed": 42, "num_ctx": 1024}


def test_defaults_apply():
    params = build_params(DEFAULTS)
    assert params.temperature == 0.0
    assert params.stop == ()
    assert params.think is False


def test_overrides_apply():
    params = build_params(DEFAULTS, {"temperature": 1.1, "stop": ["END"]})
    assert params.temperature == 1.1
    assert params.stop == ("END",)


@pytest.mark.parametrize(
    "override",
    [
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"top_p": 0.0},
        {"top_p": 1.5},
        {"max_tokens": 0},
        {"seed": -1},
        {"num_ctx": 128},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"stop": [""]},
        {"stop": ["x" * 65]},
        {"max_tokens": 2048},  # > num_ctx 1024
        {"unexpected": 1},
    ],
)
def test_invalid_values_become_schema_errors(override):
    with pytest.raises(SchemaError, match="invalid generation parameters"):
        build_params(DEFAULTS, override)


def test_params_are_frozen():
    params = build_params(DEFAULTS)
    with pytest.raises(Exception):
        params.temperature = 1.0  # type: ignore[misc]


def test_as_dict_round_trips():
    params = build_params(DEFAULTS, {"think": True})
    assert GenerationParams(**params.as_dict()) == params
