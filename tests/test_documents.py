"""Regression tests for LangChain document conversion."""

from langchain_core.documents import Document

from financial_filings_rag.documents import create_document


def test_document_preserves_effective_content_and_provenance():
    metadata = {
        "ticker": "TEST",
        "company": "Example Company",
        "cik": 123,
        "fiscal_year": 2025,
        "form": "10-K",
        "accession_number": "test-accession",
        "report_date": "2025-12-31",
        "filing_date": "2026-02-01",
        "source_url": "https://example.com/filing",
        "canonical_sha256": "test-hash",
    }

    record = {
        "chunk_id": "test-chunk",
        "embedding_token_count": 20,
        "native_chunk": {
            "index": 0,
            "header": "Example Company",
            "display_page_map": {"3": 1},
            "element_ids": ["table-1:part-0"],
            "has_table": True,
            "content": "Incomplete native content",
        },
        "rendered_pages": [
            {
                "page": 3,
                "content": "Statement of Cash Flows",
            }
        ],
    }

    document = create_document(
        record,
        metadata,
        {"config_version": "v2"},
    )

    assert isinstance(document, Document)
    assert document.id == record["chunk_id"]
    assert document.page_content == ("Example Company\n\nStatement of Cash Flows")

    for key, value in metadata.items():
        assert document.metadata[key] == value

    assert document.metadata["pages"] == [3]
    assert document.metadata["display_page_map"] == {"3": 1}
    assert document.metadata["element_ids"] == ["table-1:part-0"]
    assert document.metadata["has_table"] is True
    assert document.metadata["embedding_token_count"] == 20
    assert document.metadata["chunking_config_version"] == "v2"

    assert Document.model_validate(document.model_dump(mode="json")) == document
