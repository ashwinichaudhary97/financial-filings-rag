"""Split oversized embedding inputs without silent truncation."""

import re
from collections.abc import Callable

from financial_filings_rag.table_context import (
    extract_table_header,
    nonblank_lines,
)


def fits_budget(
    content: str,
    header: str,
    tokenizer,
    max_length: int,
) -> bool:
    """Measure the complete embedding input."""
    text = f"{header}\n\n{content}" if header else content
    encoding = tokenizer.encode(text, add_special_tokens=True)
    return len(encoding.ids) <= max_length


def pack_units(
    units: list[str],
    fits: Callable[[str], bool],
    separator: str,
    prefix: str = "",
) -> list[str]:
    """Pack indivisible units while preserving their order."""
    fragments = []
    current = []

    def render(items: list[str]) -> str:
        body = separator.join(items)
        return f"{prefix}{separator}{body}" if prefix else body

    for unit in units:
        if not fits(render([unit])):
            raise ValueError("Indivisible content exceeds token budget")

        if current and not fits(render([*current, unit])):
            fragments.append(render(current))
            current = []

        current.append(unit)

    if current:
        fragments.append(render(current))

    return fragments


def split_long_sentence(
    sentence: str,
    fits: Callable[[str], bool],
) -> list[str]:
    """Split an oversized sentence at whitespace boundaries."""
    words = sentence.split()

    return pack_units(
        units=words,
        fits=fits,
        separator=" ",
    )


def split_narrative(
    content: str,
    fits: Callable[[str], bool],
) -> list[str]:
    """Preserve sentence boundaries whenever possible."""
    if fits(content):
        return [content]

    sentences = re.split(r"(?<=[.!?])\s+", content.strip())
    units = []

    for sentence in sentences:
        if not sentence:
            continue

        if fits(sentence):
            units.append(sentence)
        else:
            units.extend(split_long_sentence(sentence, fits))

    return pack_units(
        units=units,
        fits=fits,
        separator=" ",
    )


def split_table(
    content: str,
    fits: Callable[[str], bool],
) -> list[str]:
    """Split table rows while repeating the existing header context."""
    if fits(content):
        return [content]

    lines = nonblank_lines(content)
    header = extract_table_header(content)

    if not header:
        raise ValueError("Oversized table has no identifiable header")

    rows = lines[len(header) :]

    if not rows:
        raise ValueError("Table header exceeds token budget")

    return pack_units(
        units=rows,
        fits=fits,
        separator="\n",
        prefix="\n".join(header),
    )


OVERFLOW_POLICY_VERSION = 1


def split_rendered_blocks(
    blocks: list[dict],
    header: str,
    tokenizer,
    max_length: int,
) -> list[list[dict]]:
    """Split and pack rendered blocks within the embedding budget."""
    from financial_filings_rag.table_context import group_rendered_pages

    def fits(content: str) -> bool:
        return fits_budget(
            content,
            header,
            tokenizer,
            max_length,
        )

    def fits_blocks(items: list[dict]) -> bool:
        content = "\n\n".join(page["content"] for page in group_rendered_pages(items))
        return fits(content)

    units = []

    for block in blocks:
        content = block["content"]

        if not content.strip():
            continue

        if fits(content):
            parts = [content]
        elif block["block_type"] == "Table":
            parts = split_table(content, fits)
        else:
            parts = split_narrative(content, fits)

        units.extend({**block, "content": part} for part in parts)

    fragments = []
    current = []

    for unit in units:
        if current and not fits_blocks([*current, unit]):
            fragments.append(current)
            current = []

        current.append(unit)

    if current:
        fragments.append(current)

    if not fragments or not all(fits_blocks(fragment) for fragment in fragments):
        raise ValueError("Invalid overflow fragments")

    return fragments
