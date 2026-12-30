"""No credential may exist in the repository, in source or in docs.

This is a static check, not a proof: it looks for the shapes of keys that are
common in this ecosystem. The real defence is that ``Settings`` only reads the
environment and ``.env`` is git-ignored.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".venv", ".git", "models", "results", "__pycache__", ".pytest_cache"}

PATTERNS = [
    re.compile(r"sk-[A-Za-z0-9]{16,}"),          # OpenAI-style
    re.compile(r"sk-ant-[A-Za-z0-9\-_]{16,}"),   # Anthropic-style
    re.compile(r"hf_[A-Za-z0-9]{20,}"),          # Hugging Face
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),         # GitHub
    re.compile(r"AKIA[0-9A-Z]{16}"),             # AWS access key id
    re.compile(r"-----BEGIN (?:RSA |EC )?PRIVATE KEY-----"),
]


def repo_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix in {".png", ".pyc", ".zip", ".jsonl"}:
            continue
        if path.name == ".env":  # local, git-ignored
            continue
        files.append(path)
    return files


def test_no_key_like_strings_in_repository():
    hits: list[str] = []
    for path in repo_files():
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for pattern in PATTERNS:
            for match in pattern.finditer(text):
                hits.append(f"{path.relative_to(ROOT)}: {match.group(0)[:12]}…")
    assert not hits, "credential-like strings found:\n" + "\n".join(hits)


def test_dotenv_is_ignored_but_example_is_committed():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.split()
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "LLM_API_KEY" in example
    # The example must ship the key commented out, never with a value.
    for line in example.splitlines():
        if line.strip().startswith("LLM_API_KEY="):
            pytest.fail(f".env.example contains an active key line: {line!r}")
        if line.strip().startswith("# LLM_API_KEY="):
            assert line.strip() == "# LLM_API_KEY=", "the template must not contain a placeholder key"


def test_config_module_reads_env_only():
    source = (ROOT / "src" / "llm_lab" / "config.py").read_text(encoding="utf-8")
    assert "os.environ" in source
    assert "api_key" in source
    # No literal assignment of a credential.
    assert not re.search(r'api_key\s*=\s*["\'][^"\']+["\']', source)
