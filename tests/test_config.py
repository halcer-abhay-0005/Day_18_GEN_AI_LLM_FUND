"""Configuration comes from the environment and fails loudly when wrong."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_lab.config import Settings, load_env_file
from llm_lab.errors import ConfigError


def test_defaults_need_no_credentials():
    settings = Settings.from_env(env={}, env_file=None)
    assert settings.backend == "ollama"
    assert settings.model == "qwen3:8b"
    assert settings.api_key is None
    assert settings.temperature == 0.0
    assert settings.num_ctx == 4096


def test_env_overrides_and_types():
    settings = Settings.from_env(
        env={
            "LLM_MODEL": "qwen3:4b",
            "LLM_TEMPERATURE": "0.7",
            "LLM_TOP_P": "0.9",
            "LLM_MAX_TOKENS": "512",
            "LLM_SEED": "7",
            "LLM_THINK": "true",
            "LLM_STOP": "STOP|END",
            "LLM_PRICE_IN_PER_MTOK": "3",
        },
        env_file=None,
    )
    assert settings.model == "qwen3:4b"
    assert settings.temperature == 0.7
    assert settings.max_tokens == 512
    assert settings.seed == 7
    assert settings.think is True
    assert settings.stop == ("STOP", "END")
    assert settings.price_in_per_mtok == 3.0


def test_unknown_key_is_an_error_not_a_silent_typo():
    with pytest.raises(ConfigError, match="LLM_TEMPERATUR"):
        Settings.from_env(env={"LLM_TEMPERATUR": "0.5"}, env_file=None)


def test_out_of_range_temperature_rejected():
    with pytest.raises(ConfigError, match="temperature"):
        Settings.from_env(env={"LLM_TEMPERATURE": "3"}, env_file=None)


def test_non_numeric_value_rejected():
    with pytest.raises(ConfigError, match="expected a number"):
        Settings.from_env(env={"LLM_TOP_P": "high"}, env_file=None)


def test_max_tokens_above_context_rejected():
    with pytest.raises(ConfigError, match="cannot exceed num_ctx"):
        Settings.from_env(env={"LLM_MAX_TOKENS": "4000", "LLM_NUM_CTX": "1024"}, env_file=None)


def test_hosted_backend_requires_a_key():
    with pytest.raises(ConfigError, match="LLM_API_KEY"):
        Settings.from_env(env={"LLM_BACKEND": "openai"}, env_file=None)


def test_hosted_backend_accepts_key_and_redacts_it():
    settings = Settings.from_env(
        env={"LLM_BACKEND": "openai", "LLM_API_KEY": "sk-test-not-a-real-key"},
        env_file=None,
    )
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "sk-test-not-a-real-key"
    dumped = json.dumps(settings.redacted())
    assert "sk-test-not-a-real-key" not in dumped
    assert settings.redacted()["api_key"] == "set"


def test_env_file_parsing_comments_quotes_and_export(tmp_path: Path):
    path = tmp_path / ".env"
    path.write_text(
        "# comment\n"
        "\n"
        "export LLM_MODEL='qwen3:14b'\n"
        'LLM_TEMPERATURE="0.3"\n'
        "LLM_STOP=a\\nb|END\n",
        encoding="utf-8",
    )
    values = load_env_file(path)
    assert values["LLM_MODEL"] == "qwen3:14b"
    assert values["LLM_TEMPERATURE"] == "0.3"
    settings = Settings.from_env(env={}, env_file=path)
    assert settings.model == "qwen3:14b"
    assert settings.temperature == 0.3
    assert settings.stop == ("a\\nb", "END")


def test_process_env_wins_over_file(tmp_path: Path):
    path = tmp_path / ".env"
    path.write_text("LLM_MODEL=from-file\n", encoding="utf-8")
    settings = Settings.from_env(env={"LLM_MODEL": "from-env"}, env_file=path)
    assert settings.model == "from-env"


def test_empty_values_mean_unset(tmp_path: Path):
    path = tmp_path / ".env"
    path.write_text("LLM_API_KEY=\nLLM_MODEL=\n", encoding="utf-8")
    settings = Settings.from_env(env={}, env_file=path)
    assert settings.api_key is None
    assert settings.model == "qwen3:8b"


def test_bad_env_file_line_names_the_line(tmp_path: Path):
    path = tmp_path / ".env"
    path.write_text("LLM_MODEL=qwen3:8b\nthis-is-not-a-pair\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=":2:"):
        load_env_file(path)
