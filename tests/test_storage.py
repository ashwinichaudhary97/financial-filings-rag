"""Regression tests for canonical filing storage."""

import json

import pytest

from financial_filings_rag.storage import (
    compute_canonical_hash,
    store_document,
    validate_pages,
)


@pytest.fixture
def filing():
    """Provide a minimal synthetic filing."""
    metadata = {
        "accession_number": "test-accession",
        "schema_version": 1,
        "page_count": 1,
        "section_count": 1,
    }

    pages = [
        {
            "number": 1,
            "content": "Revenue: 100",
            "elements": [
                {
                    "id": "element-1",
                    "content": "Revenue: 100",
                    "content_start_offset": 0,
                    "content_end_offset": 12,
                }
            ],
        }
    ]

    sections = [{"item": "ITEM 8", "pages": pages}]

    return metadata, pages, sections


def test_canonical_hash(filing):
    _, pages, _ = filing

    original_hash = compute_canonical_hash(pages)

    assert len(original_hash) == 64
    assert compute_canonical_hash(pages) == original_hash

    pages[0]["display_page"] = 5
    assert compute_canonical_hash(pages) == original_hash

    pages[0]["content"] = "Revenue: 200"
    assert compute_canonical_hash(pages) != original_hash


def test_invalid_offsets(filing):
    _, pages, _ = filing

    pages[0]["elements"][0]["content_end_offset"] = 11

    with pytest.raises(ValueError, match="Offset content mismatch"):
        validate_pages(pages)


def test_invalid_page_order(filing):
    _, pages, _ = filing

    pages.append(pages[0].copy())

    with pytest.raises(ValueError, match="unique and ordered"):
        validate_pages(pages)


def test_lossless_storage(filing, tmp_path):
    metadata, pages, sections = filing

    destination = store_document(metadata, pages, sections, tmp_path)
    document = json.loads(destination.read_text(encoding="utf-8"))

    assert document["pages"] == pages
    assert document["sections"] == sections
    assert document["metadata"] == {
        **metadata,
        "storage_schema_version": 2,
        "canonical_sha256": compute_canonical_hash(pages),
    }


def test_idempotent_storage(filing, tmp_path):
    metadata, pages, sections = filing

    destination = store_document(metadata, pages, sections, tmp_path)
    original_bytes = destination.read_bytes()
    original_mtime = destination.stat().st_mtime_ns

    assert store_document(metadata, pages, sections, tmp_path) == destination
    assert destination.read_bytes() == original_bytes
    assert destination.stat().st_mtime_ns == original_mtime


def test_conflicting_document(filing, tmp_path):
    metadata, pages, sections = filing

    destination = store_document(metadata, pages, sections, tmp_path)
    original_bytes = destination.read_bytes()

    conflicting_metadata = {**metadata, "company": "Conflict test"}

    with pytest.raises(ValueError, match="Conflicting canonical document"):
        store_document(conflicting_metadata, pages, sections, tmp_path)

    assert destination.read_bytes() == original_bytes
