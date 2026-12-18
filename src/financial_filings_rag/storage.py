"""Validate and store canonical parsed filings."""

import hashlib
import json
from pathlib import Path


def compute_canonical_hash(pages: list[dict]) -> str:
    """Hash ordered physical page numbers and exact content."""
    canonical = [
        {"number": page["number"], "content": page["content"]} for page in pages
    ]
    serialized = json.dumps(
        canonical,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def validate_pages(pages: list[dict]) -> None:
    """Validate physical page ordering and native element offsets."""
    if not pages:
        raise ValueError("No physical pages")

    numbers = [page["number"] for page in pages]

    if numbers != sorted(set(numbers)):
        raise ValueError("Page numbers must be unique and ordered")

    element_ids = set()

    for page in pages:
        content = page["content"]

        if not content.strip():
            raise ValueError(f"Empty page: {page['number']}")

        for element in page["elements"]:
            element_id = element["id"]
            start = element["content_start_offset"]
            end = element["content_end_offset"]

            if not element_id or element_id in element_ids:
                raise ValueError(f"Missing or duplicate element ID: {element_id}")

            element_ids.add(element_id)

            # SEC2MD may retain elements removed from canonical page text.
            if start is None and end is None:
                continue

            if start is None or end is None:
                raise ValueError(f"Incomplete offsets: {element_id}")

            if not 0 <= start < end <= len(content):
                raise ValueError(f"Invalid offsets: {element_id}")

            if content[start:end] != element["content"]:
                raise ValueError(f"Offset content mismatch: {element_id}")


def store_document(
    metadata: dict,
    pages: list[dict],
    sections: list[dict],
    output_dir: Path,
) -> Path:
    """Validate and persist a filing without overwriting conflicts."""
    validate_pages(pages)

    if not sections:
        raise ValueError("No extracted sections")

    if metadata["page_count"] != len(pages):
        raise ValueError("Page count mismatch")

    if metadata["section_count"] != len(sections):
        raise ValueError("Section count mismatch")

    document = {
        "metadata": {
            **metadata,
            "storage_schema_version": 2,
            "canonical_sha256": compute_canonical_hash(pages),
        },
        "pages": pages,
        "sections": sections,
    }

    destination = output_dir / f"{metadata['accession_number']}.json"

    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))

        if existing != document:
            raise ValueError(f"Conflicting canonical document: {destination}")

        return destination

    output_dir.mkdir(parents=True, exist_ok=True)

    with destination.open("x", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, indent=2)
        file.write("\n")

    return destination
