"""Tokenization inspection for Qwen3 and two reference tokenizers.

The model we actually call is ``qwen3:8b`` served by Ollama, so the *real*
tokenizer is Qwen3's byte-level BPE, loaded from the official
``tokenizer.json`` (vocab 151,936). ``tiktoken``'s ``cl100k_base`` (GPT-4) and
``o200k_base`` (GPT-4o) are included only as reference points: the same text
costs a different number of tokens under a different vocabulary, which is the
first reason "character count" and "token count" are not interchangeable.

Nothing here guesses: :func:`count_qwen` returns the exact number of ids the
model will see, and ``scripts/inspect_tokens.py`` cross-checks a sample against
Ollama's own ``prompt_eval_count``.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .config import ROOT

QWEN_TOKENIZER_PATH = ROOT / "models" / "qwen3_tokenizer.json"

#: Ids the tokenizer can actually emit (0..151668, 26 of them added tokens).
QWEN_TOKENIZER_VOCAB_SIZE = 151_669
#: Rows in the model's embedding matrix. The 267 extra rows are unused padding,
#: which is why "vocab size" in a config file and in tokenizer.json disagree.
QWEN_MODEL_VOCAB_SIZE = 151_936

# ---------------------------------------------------------------------------
# GPT-2 style byte <-> printable-unicode table, needed to render BPE pieces.
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> dict[int, str]:
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    mapping = {b: chr(b) for b in printable}
    extra = 0
    for byte in range(256):
        if byte not in mapping:
            mapping[byte] = chr(256 + extra)
            extra += 1
    return mapping


_BYTE_ENCODER = _bytes_to_unicode()
_BYTE_DECODER = {char: byte for byte, char in _BYTE_ENCODER.items()}


def piece_to_bytes(piece: str) -> bytes:
    """Reverse the printable-unicode mapping back to the raw UTF-8 bytes."""
    try:
        return bytes(_BYTE_DECODER[char] for char in piece)
    except KeyError as exc:  # pragma: no cover - only exotic added tokens
        raise ValueError(f"not a byte-level piece: {piece!r}") from exc


def display_piece(piece: str) -> str:
    """Human-readable rendering: spaces become ``␣``, newlines ``\\n``.

    A piece that is only *part* of a multi-byte character (Devanagari, emoji)
    cannot be decoded alone; those are shown as ``⟨e0 a4 a8⟩`` so the split is
    visible instead of hidden behind a replacement glyph.
    """
    raw = piece_to_bytes(piece)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return "⟨" + " ".join(f"{byte:02x}" for byte in raw) + "⟩"
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t").replace("\r", "\\r").replace(" ", "␣")


# ---------------------------------------------------------------------------
# Qwen3 tokenizer
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def load_qwen(path: str | Path = QWEN_TOKENIZER_PATH):
    """Load and compile the Qwen3 BPE tokenizer once per process."""
    from tokenizers import Tokenizer

    tokenizer_path = Path(path)
    if not tokenizer_path.exists():
        raise FileNotFoundError(
            f"Qwen3 tokenizer.json not found at {tokenizer_path}. "
            "Run `make tokenizer` (downloads the 11 MB file from the Qwen3-8B repo)."
        )
    return Tokenizer.from_file(str(tokenizer_path)).compile()


def count_qwen(text: str) -> int:
    """Exact number of Qwen3 tokens, no special tokens added."""
    return len(load_qwen().encode(text, add_special_tokens=False).ids)


def qwen_pieces(text: str) -> list[dict[str, object]]:
    """Token id, raw piece, and readable rendering for every token."""
    ids = load_qwen().encode(text, add_special_tokens=False).ids
    tokenizer = load_qwen()
    pieces = []
    for token_id in ids:
        raw = tokenizer.id_to_token(token_id)
        pieces.append({"id": token_id, "piece": raw, "display": display_piece(raw)})
    return pieces


# ---------------------------------------------------------------------------
# Reference tokenizers
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def tiktoken_encoders() -> dict[str, object]:
    """OpenAI reference tokenizers. Empty dict if tiktoken is unavailable.

    ``get_encoding`` downloads the BPE ranks on first use (~1.5 MB, cached by
    tiktoken). A failure here must not break the report, so it degrades to {}.
    """
    encoders: dict[str, object] = {}
    try:
        import tiktoken

        for name in ("cl100k_base", "o200k_base"):
            try:
                encoders[name] = tiktoken.get_encoding(name)
            except Exception:  # pragma: no cover - offline machine
                continue
    except ImportError:  # pragma: no cover
        return {}
    return encoders


def count_reference(text: str) -> dict[str, int | None]:
    counts: dict[str, int | None] = {}
    for name, encoder in tiktoken_encoders().items():
        try:
            counts[name] = len(encoder.encode(text, disallowed_special=()))  # type: ignore[attr-defined]
        except Exception:  # pragma: no cover
            counts[name] = None
    return counts


# ---------------------------------------------------------------------------
# Per-sample report
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"\S+")


@dataclass
class TokenReport:
    label: str
    text: str
    chars: int
    bytes: int
    words: int
    qwen_tokens: int
    reference: dict[str, int | None] = field(default_factory=dict)

    @property
    def chars_per_token(self) -> float:
        return self.chars / self.qwen_tokens if self.qwen_tokens else 0.0

    @property
    def bytes_per_token(self) -> float:
        return self.bytes / self.qwen_tokens if self.qwen_tokens else 0.0

    @property
    def tokens_per_word(self) -> float:
        return self.qwen_tokens / self.words if self.words else 0.0

    @property
    def heuristic_tokens(self) -> int:
        """The common ``chars / 4`` rule of thumb, for calibration only."""
        return max(1, round(self.chars / 4))

    @property
    def heuristic_error_pct(self) -> float:
        if not self.qwen_tokens:
            return 0.0
        return 100.0 * (self.heuristic_tokens - self.qwen_tokens) / self.qwen_tokens

    def as_row(self) -> dict[str, object]:
        row: dict[str, object] = {
            "label": self.label,
            "chars": self.chars,
            "bytes": self.bytes,
            "words": self.words,
            "qwen3_tokens": self.qwen_tokens,
            "chars_per_token": round(self.chars_per_token, 3),
            "bytes_per_token": round(self.bytes_per_token, 3),
            "tokens_per_word": round(self.tokens_per_word, 3),
            "chars_div_4_estimate": self.heuristic_tokens,
            "estimate_error_pct": round(self.heuristic_error_pct, 1),
        }
        for name, count in self.reference.items():
            row[f"{name}_tokens"] = count
        return row


def analyze(label: str, text: str) -> TokenReport:
    return TokenReport(
        label=label,
        text=text,
        chars=len(text),
        bytes=len(text.encode("utf-8")),
        words=len(_WORD_RE.findall(text)),
        qwen_tokens=count_qwen(text),
        reference=count_reference(text),
    )


def analyze_many(samples: Iterable[tuple[str, str]]) -> list[TokenReport]:
    return [analyze(label, text) for label, text in samples]
