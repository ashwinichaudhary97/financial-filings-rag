"""Prepare canonical-aligned elements for native chunking."""

import re
from collections import Counter
from copy import deepcopy

ALIGNMENT_POLICY_VERSION = 1

RUNNING_HEADER = re.compile(
    r"PART\s+[IVX]+\s+Item\s+\d+[A-Z]?"
    r"(?:\s*,\s*\d+[A-Z]?)*",
    re.IGNORECASE,
)


def is_running_header(content: str) -> bool:
    """Identify SEC part and item running-header content."""
    return RUNNING_HEADER.fullmatch(content.strip()) is not None


def recover_element(element: dict, page_content: str) -> dict | None:
    """Recover a unique canonical match after a verified header."""
    content = element["content"]

    if is_running_header(content):
        return None

    lines = content.splitlines(keepends=True)

    for index in range(len(lines)):
        prefix = "".join(lines[:index]).strip()
        candidate = "".join(lines[index:]).strip()

        if prefix and not is_running_header(prefix):
            continue

        if not candidate:
            continue

        start = page_content.find(candidate)

        if start < 0:
            continue

        if page_content.find(candidate, start + 1) >= 0:
            continue

        return {
            **element,
            "content": candidate,
            "content_start_offset": start,
            "content_end_offset": start + len(candidate),
        }

    return None


def is_page_number_element(element: dict, page: dict) -> bool:
    """Identify standalone text matching a page number."""
    numbers = {str(page["number"])}

    if page.get("display_page") is not None:
        numbers.add(str(page["display_page"]))

    return (
        element["kind"] in {"text", "paragraph"}
        and element["content"].strip() in numbers
    )


def prepare_chunking_pages(
    pages: list[dict],
) -> tuple[list[dict], dict]:
    """Prepare retrieval elements without mutating canonical storage."""
    prepared = deepcopy(pages)
    counts = Counter()
    unresolved = []

    for page in prepared:
        elements = []

        occupied = [
            element
            for element in page["elements"]
            if element["content_start_offset"] is not None
            and element["content_end_offset"] is not None
        ]

        for element in page["elements"]:
            start = element["content_start_offset"]
            end = element["content_end_offset"]

            if start is not None and end is not None:
                elements.append(element)
                counts["unchanged"] += 1
                continue

            if start is not None or end is not None:
                raise ValueError(f"Incomplete offsets: {element['id']}")

            if is_running_header(element["content"]):
                counts["excluded_running_headers"] += 1
                continue

            recovered = recover_element(
                element,
                page["content"],
            )

            if recovered is not None:
                start = recovered["content_start_offset"]
                end = recovered["content_end_offset"]

                conflicts = [
                    other
                    for other in occupied
                    if start < other["content_end_offset"]
                    and end > other["content_start_offset"]
                ]

                if any(
                    not (
                        recovered["kind"] == "table"
                        and is_page_number_element(other, page)
                        and start <= other["content_start_offset"]
                        and other["content_end_offset"] <= end
                    )
                    for other in conflicts
                ):
                    recovered = None

            if recovered is None:
                unresolved.append(
                    {
                        "page": page["number"],
                        "element_id": element["id"],
                        "kind": element["kind"],
                        "content": element["content"],
                    }
                )
                elements.append(element)
                counts["unresolved"] += 1
                continue

            elements.append(recovered)
            occupied.append(recovered)
            counts["recovered"] += 1

        page["elements"] = elements

    return prepared, {
        "policy_version": ALIGNMENT_POLICY_VERSION,
        "counts": dict(counts),
        "unresolved": unresolved,
    }
