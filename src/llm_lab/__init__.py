"""Day 18 — GenAI & LLM fundamentals: a small, auditable inference lab.

The package is deliberately split so each claim in the report can be traced to
one module:

``config``      environment-only configuration (no hard-coded credentials)
``errors``      domain exceptions, including the Day 3 ``SchemaError`` analogue
``tokenizer``   the real Qwen3 BPE tokenizer plus reference tokenizers
``client``      thin HTTP backends (local Ollama, hosted OpenAI-compatible)
``wrapper``     validated generation params, retries, telemetry, cost
``evalset``     the pre-registered evaluation set and its deterministic scorers
``evaluate``    the runner that writes every sample, pass or fail
``api``         FastAPI surface for the ticket + generation exercises
"""

from __future__ import annotations

__version__ = "1.0.0"

from .config import Settings
from .errors import BackendError, ConfigError, LLMLabError, NotFoundError, SchemaError
from .wrapper import GenerationParams, InferenceWrapper, Run

__all__ = [
    "Settings",
    "BackendError",
    "ConfigError",
    "LLMLabError",
    "NotFoundError",
    "SchemaError",
    "GenerationParams",
    "InferenceWrapper",
    "Run",
    "__version__",
]
