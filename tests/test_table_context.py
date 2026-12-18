"""Regression tests for financial table context preservation."""

from financial_filings_rag.table_context import (
    extract_table_header,
    normalize_evidence_text,
    render_chunk_pages,
    render_table_fragment,
)

HEADER = (
    "**Example Company**\n"
    "**STATEMENT OF CASH FLOWS**\n"
    "(In millions)\n"
    "| Metric | 2025 | 2024 |\n"
    "| --- | --- | --- |"
)

PARENT = (
    HEADER
    + "\n| Operating cash flow | 100 | 90 |"
    + "\n| Capital expenditure | ( 20 ) | ( 15 ) |"
)


def test_normalization_preserves_financial_values():
    assert (
        normalize_evidence_text("| Capital expenditure | ( 20 ) |")
        == "|Capital expenditure|( 20 )|"
    )

    assert normalize_evidence_text("| Revenue | 100 |") != normalize_evidence_text(
        "| Revenue | 101 |"
    )


def test_header_extraction_preserves_context():
    assert extract_table_header(PARENT) == HEADER.splitlines()


def test_initial_fragment_remains_unchanged():
    assert render_table_fragment(PARENT, PARENT) == PARENT


def test_continuation_restores_missing_context():
    fragment = (
        "**Example Company**\n"
        "**STATEMENT OF CASH FLOWS**\n"
        "|...|\n"
        "| Capital expenditure | ( 20 ) | ( 15 ) |"
    )

    rendered = render_table_fragment(fragment, PARENT)

    assert rendered.startswith(HEADER)
    assert "| Capital expenditure | ( 20 ) | ( 15 ) |" in rendered
    assert rendered.count("**Example Company**") == 1
    assert rendered.count("**STATEMENT OF CASH FLOWS**") == 1


def test_continuation_preserves_repeated_body_rows():
    row = "| Other | 10 | 20 |"
    fragment = f"**Example Company**\n|...|\n{row}\n{row}"

    rendered = render_table_fragment(fragment, PARENT)

    assert rendered.count(row) == 2


def test_irregular_table_remains_unchanged():
    content = "Narrative audit disclosure without a table header."

    assert extract_table_header(content) == []
    assert render_table_fragment(content, content) == content


def test_renderer_uses_native_element_content():
    native = {
        "elements": [{"id": "table-1", "content": PARENT}],
        "blocks": [
            {
                "block_type": "Table",
                "content": "Incomplete minified content",
                "page": 3,
                "element_ids": ["table-1"],
            },
            {
                "block_type": "Text",
                "content": "Accompanying disclosure.",
                "page": 4,
                "element_ids": ["text-1"],
            },
        ],
    }

    pages = render_chunk_pages(
        native,
        {"table-1": {"content": PARENT}},
    )

    assert pages == [
        {"page": 3, "content": PARENT},
        {"page": 4, "content": "Accompanying disclosure."},
    ]
