"""Regression tests for chunk identity and content access."""

from financial_filings_rag.chunking import (
    create_chunk_id,
    get_chunk_content,
    get_chunk_pages,
    get_embedding_text,
)


def test_chunk_id_is_deterministic():
    metadata = {
        "accession_number": "test-accession",
        "canonical_sha256": "test-hash",
    }
    config = {"config_version": "v1"}

    first = create_chunk_id(metadata, config, "0.1.25", 0, "Revenue")
    second = create_chunk_id(metadata, config, "0.1.25", 0, "Revenue")

    assert first == second


def test_chunk_id_changes_with_content():
    metadata = {
        "accession_number": "test-accession",
        "canonical_sha256": "test-hash",
    }
    config = {"config_version": "v1"}

    assert create_chunk_id(metadata, config, "0.1.25", 0, "Revenue") != create_chunk_id(
        metadata, config, "0.1.25", 0, "Net income"
    )


def test_chunk_id_changes_with_configuration():
    metadata = {
        "accession_number": "test-accession",
        "canonical_sha256": "test-hash",
    }

    assert create_chunk_id(
        metadata, {"config_version": "v1"}, "0.1.25", 0, "Revenue"
    ) != create_chunk_id(metadata, {"config_version": "v2"}, "0.1.25", 0, "Revenue")


def test_native_content_access():
    record = {
        "native_chunk": {
            "content": "Revenue",
            "embedding_text": "Company\n\nRevenue",
            "pages": [{"page": 1, "content": "Revenue"}],
        }
    }

    assert get_chunk_content(record) == "Revenue"
    assert get_embedding_text(record) == "Company\n\nRevenue"
    assert get_chunk_pages(record) == [{"page": 1, "content": "Revenue"}]


def test_enriched_content_access():
    record = {
        "native_chunk": {
            "header": "Company",
            "content": "Native content",
            "embedding_text": "Native embedding",
        },
        "rendered_pages": [
            {"page": 1, "content": "Statement title"},
            {"page": 2, "content": "Revenue"},
        ],
    }

    assert get_chunk_content(record) == ("Statement title\n\nRevenue")
    assert get_embedding_text(record) == ("Company\n\nStatement title\n\nRevenue")
    assert len(get_chunk_pages(record)) == 2
