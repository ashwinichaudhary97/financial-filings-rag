"""Preserve canonical financial context in native table fragments."""

import re


def normalize_evidence_text(text: str) -> str:
    """Normalize insignificant Markdown whitespace."""
    text = re.sub(r"[ \t]*\|[ \t]*", "|", text)
    return re.sub(r"\s+", " ", text).strip()


def nonblank_lines(content: str) -> list[str]:
    """Return nonblank lines in their original order."""
    return [line.strip() for line in content.splitlines() if line.strip()]


def is_table_separator(line: str) -> bool:
    """Identify a Markdown table separator row."""
    line = line.strip()

    if not line.startswith("|") or not line.endswith("|"):
        return False

    cells = line[1:-1].split("|")

    return bool(cells) and all(
        re.fullmatch(r":?-{3,}:?", cell.strip()) for cell in cells
    )


def extract_table_header(content: str) -> list[str]:
    """Extract canonical context through the table separator."""
    lines = nonblank_lines(content)

    for index, line in enumerate(lines):
        if is_table_separator(line):
            return lines[: index + 1]

    return []


def render_table_fragment(
    fragment: str,
    parent_content: str,
) -> str:
    """Restore canonical context to a native table continuation."""
    lines = nonblank_lines(fragment)
    header = extract_table_header(parent_content)

    if "|...|" not in lines[:5] or not header:
        return fragment

    header_keys = {normalize_evidence_text(line) for line in header}

    body_start = 0

    while body_start < len(lines):
        if normalize_evidence_text(lines[body_start]) not in header_keys:
            break

        body_start += 1

    return "\n".join(header + lines[body_start:])


def render_chunk_blocks(
    native_chunk: dict,
    canonical_elements: dict,
) -> list[dict]:
    """Render native blocks while preserving their source metadata."""
    native_elements = {element["id"]: element for element in native_chunk["elements"]}

    rendered = []

    for block in native_chunk["blocks"]:
        content = block["content"]

        if block["block_type"] == "Table":
            element_ids = block["element_ids"]

            if len(element_ids) != 1:
                raise ValueError(f"Unsupported table block: {element_ids}")

            element_id = element_ids[0]

            parent_id = (
                element_id
                if element_id in canonical_elements
                else re.sub(r":part-\d+$", "", element_id)
            )

            content = render_table_fragment(
                fragment=native_elements[element_id]["content"],
                parent_content=canonical_elements[parent_id]["content"],
            )

        rendered.append({**block, "content": content})

    return rendered


def group_rendered_pages(blocks: list[dict]) -> list[dict]:
    """Group rendered blocks by physical page."""
    page_blocks = {}

    for block in blocks:
        page_blocks.setdefault(block["page"], []).append(block["content"])

    return [
        {
            "page": page,
            "content": "\n\n".join(contents),
        }
        for page, contents in page_blocks.items()
    ]


def render_chunk_pages(
    native_chunk: dict,
    canonical_elements: dict,
) -> list[dict]:
    """Render chunk content while preserving physical page attribution."""
    return group_rendered_pages(render_chunk_blocks(native_chunk, canonical_elements))
