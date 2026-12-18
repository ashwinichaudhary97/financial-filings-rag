from types import SimpleNamespace

import pytest

from financial_filings_rag.token_budget import (
    fits_budget,
    split_narrative,
    split_table,
)


class WordTokenizer:
    """Lightweight tokenizer substitute for budget tests."""

    def encode(self, text, add_special_tokens=True):
        count = len(text.split())

        if add_special_tokens:
            count += 2

        return SimpleNamespace(ids=list(range(count)))


def test_budget_includes_header_and_special_tokens():
    tokenizer = WordTokenizer()

    assert fits_budget("net income", "Apple FY2025", tokenizer, 6)
    assert not fits_budget("net income", "Apple FY2025", tokenizer, 5)


def test_valid_narrative_remains_unchanged():
    content = "Revenue increased.\n\nOperating costs declined."

    assert split_narrative(content, lambda _: True) == [content]


def test_narrative_preserves_sentence_boundaries():
    content = "Revenue increased significantly. Expenses declined slightly."
    fits = lambda text: len(text.split()) <= 4

    fragments = split_narrative(content, fits)

    assert fragments == [
        "Revenue increased significantly.",
        "Expenses declined slightly.",
    ]
    assert all(fits(fragment) for fragment in fragments)


def test_oversized_sentence_preserves_all_words():
    content = "Revenue increased across all major operating segments."
    fits = lambda text: len(text.split()) <= 3

    fragments = split_narrative(content, fits)

    assert " ".join(fragments) == content
    assert all(fits(fragment) for fragment in fragments)


def test_valid_table_remains_unchanged():
    content = "| Metric | FY2025 |\n| --- | --- |\n| Revenue | 100 |"

    assert split_table(content, lambda _: True) == [content]


def test_table_splitting_preserves_headers_and_rows():
    header = "USD millions\n| Metric | FY2025 |\n| --- | --- |"
    rows = [
        "| Revenue | 100 |",
        "| Expenses | 60 |",
        "| Income | 40 |",
    ]

    content = "\n".join([header, *rows])
    fits = lambda text: len(text.splitlines()) <= 4

    fragments = split_table(content, fits)

    assert fragments == [f"{header}\n{row}" for row in rows]
    assert all(fits(fragment) for fragment in fragments)


def test_indivisible_table_row_is_rejected():
    content = "| Metric | FY2025 |\n| --- | --- |\n| Revenue | 100 |"

    with pytest.raises(ValueError, match="Indivisible content"):
        split_table(
            content,
            lambda text: len(text.splitlines()) <= 2,
        )


def test_oversized_table_without_header_is_rejected():
    with pytest.raises(ValueError, match="no identifiable header"):
        split_table("| Revenue | 100 |", lambda _: False)
