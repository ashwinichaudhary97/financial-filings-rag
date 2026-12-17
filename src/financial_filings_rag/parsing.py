"""Parse SEC filings into versioned structured documents."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

from sec2md import extract_sections, parse_filing


def parse_document(source_dir: Path, output_dir: Path) -> None:
    """Parse one filing and preserve its page and section structures."""
    metadata = json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))
    html = (source_dir / "filing.html").read_bytes()

    pages = parse_filing(
        html,
        include_elements=True,
        embed_images=False,
    )

    if not pages or any(not page.content.strip() for page in pages):
        raise ValueError(f"Missing page content: {source_dir.name}")

    sections = extract_sections(
        pages,
        filing_type=metadata["form"],
    )

    if not sections:
        raise ValueError(f"No sections extracted: {source_dir.name}")

    metadata.update(
        {
            "schema_version": 1,
            "parser": "sec2md",
            "parser_version": version("sec2md"),
            "parser_options": {
                "include_elements": True,
                "embed_images": False,
            },
            "source_sha256": hashlib.sha256(html).hexdigest(),
            "page_count": len(pages),
            "section_count": len(sections),
        }
    )

    destination = output_dir / metadata["accession_number"]

    documents = {
        "metadata.json": metadata,
        "pages.json": [page.model_dump(mode="json") for page in pages],
        "sections.json": [section.model_dump(mode="json") for section in sections],
    }

    destination.mkdir(parents=True, exist_ok=True)

    for filename, document in documents.items():
        (destination / filename).write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(
        f"Parsed: {metadata['ticker']} {metadata['fiscal_year']} | "
        f"{len(pages)} pages | {len(sections)} sections"
    )
