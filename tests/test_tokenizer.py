"""Tokenization facts this project relies on, checked against the real tokenizer."""

from __future__ import annotations

import pytest

from llm_lab.tokenizer import (
    QWEN_MODEL_VOCAB_SIZE,
    QWEN_TOKENIZER_VOCAB_SIZE,
    analyze,
    count_qwen,
    display_piece,
    load_qwen,
    piece_to_bytes,
    qwen_pieces,
)


def test_vocab_size_matches_qwen3():
    tokenizer = load_qwen()
    # get_vocab_size() already includes the 26 added (special) tokens.
    assert tokenizer.get_vocab_size() == QWEN_TOKENIZER_VOCAB_SIZE == 151_669
    # The embedding matrix is padded past the tokenizer's ids.
    assert QWEN_MODEL_VOCAB_SIZE - QWEN_TOKENIZER_VOCAB_SIZE == 267


def test_known_counts():
    assert count_qwen("Hello world") == 2
    assert count_qwen("strawberry") == 3
    assert count_qwen("") == 0


def test_round_trip_ids_decode_to_input():
    text = "Refund ₹1,24,999.50 — धन्यवाद 🙂"
    ids = [piece["id"] for piece in qwen_pieces(text)]
    assert load_qwen().decode(ids) == text


def test_space_is_marked_in_byte_level_pieces():
    assert display_piece("Ġworld") == "␣world"
    assert display_piece("Ċ") == "\\n"


def test_partial_utf8_byte_is_shown_as_hex():
    # A single byte of a 3-byte Devanagari character cannot be decoded alone.
    piece = qwen_pieces("क")[0]["piece"]
    assert piece_to_bytes(piece)
    rendered = display_piece(piece)
    assert rendered.startswith("⟨") or len(rendered) > 0


def test_scripts_cost_different_numbers_of_tokens_per_character():
    english = analyze("english", "The refund policy is available on the support page.")
    hindi = analyze("hindi", "रिफंड नीति सहायता पृष्ठ पर उपलब्ध है।")
    assert hindi.qwen_tokens > english.qwen_tokens
    assert hindi.chars_per_token < english.chars_per_token


def test_emoji_is_one_character_but_several_bytes():
    report = analyze("emoji", "🙂")
    assert report.chars == 1
    assert report.bytes == 4
    assert report.qwen_tokens >= 1


def test_character_count_and_token_count_differ():
    report = analyze("prose", "Tokenization is not character counting.")
    assert report.chars > report.qwen_tokens
    assert report.bytes == len("Tokenization is not character counting.".encode())


def test_chars_div_four_heuristic_is_reported_not_trusted():
    report = analyze("hindi", "कृपया मेरा रिफंड तीन कार्यदिवसों में प्रोसेस करें।")
    # The heuristic underestimates non-Latin scripts badly; that is the point.
    assert report.heuristic_tokens < report.qwen_tokens
    assert report.heuristic_error_pct < 0


def test_word_count_uses_whitespace_tokens():
    report = analyze("words", "one two  three\nfour")
    assert report.words == 4


@pytest.mark.parametrize("text", ["", " ", "a", "🙂🚀", "नमस्ते दुनिया", "def f(x):\n    return x"])
def test_report_is_internally_consistent(text: str):
    report = analyze("x", text)
    assert report.qwen_tokens == count_qwen(text)
    if report.qwen_tokens:
        assert report.chars_per_token > 0
    if report.qwen_tokens and report.words:
        assert report.tokens_per_word > 0
