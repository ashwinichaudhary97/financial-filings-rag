"""Convert persisted filing chunks into LangChain documents."""

import json
from collections.abc import Iterator
from pathlib import Path

from langchain_core.documents import Document

from financial_filings_rag.chunking import (
    get_chunk_pages,
    get_embedding_text,
)


def create_document(
    record: dict,
    filing_metadata: dict,
    config: dict,
) -> Document:
    """Convert a chunk record without altering its embedding input."""
    native = record["native_chunk"]

    metadata = {
        key: filing_metadata[key]
        for key in (
            "ticker",
            "company",
            "cik",
            "fiscal_year",
            "form",
            "accession_number",
            "report_date",
            "filing_date",
            "source_url",
            "canonical_sha256",
        )
    }

    metadata.update(
        {
            "chunk_index": native["index"],
            "pages": [page["page"] for page in get_chunk_pages(record)],
            "display_page_map": native["display_page_map"],
            "element_ids": native["element_ids"],
            "has_table": native["has_table"],
            "embedding_token_count": record["embedding_token_count"],
            "chunking_config_version": config["config_version"],
        }
    )

    fragment = record.get("overflow_fragment")

    if fragment is not None:
        blocks = fragment["blocks"]

        metadata["element_ids"] = list(
            dict.fromkeys(
                element_id for block in blocks for element_id in block["element_ids"]
            )
        )

        metadata["has_table"] = any(block["block_type"] == "Table" for block in blocks)

        display_map = native["display_page_map"]

        metadata["display_page_map"] = (
            {
                key: value
                for key, value in display_map.items()
                if int(key) in metadata["pages"]
            }
            if display_map
            else None
        )

        metadata["overflow_fragment_index"] = fragment["fragment_index"]
        metadata["overflow_fragment_count"] = fragment["fragment_count"]
        metadata["overflow_policy_version"] = fragment["policy_version"]

    return Document(
        id=record["chunk_id"],
        page_content=get_embedding_text(record),
        metadata=metadata,
    )


def iter_documents(chunk_dir: Path) -> Iterator[Document]:
    """Yield documents from a consistent chunk artifact collection."""
    paths = sorted(chunk_dir.glob("*.json"))

    if not paths:
        raise ValueError(f"No chunk artifacts found: {chunk_dir}")

    expected_identity = None
    seen_ids = set()

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))

        identity = (
            payload["schema_version"],
            payload["chunking_config"],
            payload["chunker_version"],
            payload["tokenizer_version"],
        )

        if expected_identity is None:
            expected_identity = identity
        elif identity != expected_identity:
            raise ValueError("Mixed chunk artifact configurations")

        if payload["chunk_count"] != len(payload["chunks"]):
            raise ValueError(f"Invalid chunk count: {path}")

        for record in payload["chunks"]:
            document = create_document(
                record,
                payload["metadata"],
                payload["chunking_config"],
            )

            if document.id in seen_ids:
                raise ValueError(f"Duplicate document ID: {document.id}")

            seen_ids.add(document.id)

            yield document
