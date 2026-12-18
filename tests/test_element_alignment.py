from copy import deepcopy

from financial_filings_rag.element_alignment import (
    prepare_chunking_pages,
    recover_element,
)


def make_element(content, start=None, end=None):
    return {
        "id": "element-1",
        "kind": "text",
        "content": content,
        "content_start_offset": start,
        "content_end_offset": end,
    }


def test_recover_substantive_content():
    body = "Revenue increased by 10 percent."
    element = make_element(f"PART II\nItem 7\n{body}")

    recovered = recover_element(element, body)

    assert recovered["content"] == body
    assert recovered["content_start_offset"] == 0
    assert recovered["content_end_offset"] == len(body)
    assert recovered["id"] == element["id"]


def test_recovery_uses_actual_page_offset():
    body = "Operating income increased."
    page = f"Financial results\n\n{body}"
    element = make_element(f"PART II\nItem 8\n{body}")

    recovered = recover_element(element, page)

    assert recovered["content_start_offset"] == page.index(body)
    assert recovered["content_end_offset"] == len(page)


def test_ambiguous_match_is_not_recovered():
    element = make_element("Revenue increased.")

    assert (
        recover_element(
            element,
            "Revenue increased.\nRevenue increased.",
        )
        is None
    )


def test_unmatched_element_is_not_discarded():
    element = make_element("Unrecognized content")
    pages = [
        {
            "number": 1,
            "content": "Financial results",
            "elements": [element],
        }
    ]

    prepared, report = prepare_chunking_pages(pages)

    assert prepared == pages
    assert report["counts"]["unresolved"] == 1


def test_aligned_element_remains_unchanged():
    body = "Financial results"
    element = make_element(body, 0, len(body))
    pages = [
        {
            "number": 1,
            "content": body,
            "elements": [element],
        }
    ]

    prepared, report = prepare_chunking_pages(pages)

    assert prepared == pages
    assert report["counts"]["unchanged"] == 1


def test_canonical_input_is_not_mutated():
    pages = [
        {
            "number": 1,
            "content": "Financial results",
            "elements": [make_element("PART II\nItem 8\nFinancial results")],
        }
    ]

    original = deepcopy(pages)

    prepared, report = prepare_chunking_pages(pages)

    assert pages == original
    assert prepared != original
    assert report["counts"]["recovered"] == 1


def test_running_header_is_excluded():
    pages = [
        {
            "number": 1,
            "content": "Financial results",
            "elements": [make_element("PART II\n\nItem 8")],
        }
    ]

    prepared, report = prepare_chunking_pages(pages)

    assert prepared[0]["elements"] == []
    assert report["counts"]["excluded_running_headers"] == 1


def test_header_is_not_recovered_from_coincidental_match():
    content = "PART IV\nItem 15"
    element = make_element(content)

    assert recover_element(element, content) is None


def test_substantive_prefix_is_not_removed():
    element = make_element("Revenue declined.\nOperating income increased.")

    assert (
        recover_element(
            element,
            "Operating income increased.",
        )
        is None
    )


def test_recovery_cannot_overlap_aligned_element():
    body = "Financial results"

    aligned = make_element(body, 0, len(body))

    unaligned = make_element(f"PART II\nItem 8\n{body}")
    unaligned["id"] = "element-2"

    pages = [
        {
            "number": 1,
            "content": body,
            "elements": [aligned, unaligned],
        }
    ]

    prepared, report = prepare_chunking_pages(pages)

    assert report["counts"]["unresolved"] == 1
    assert prepared == pages


def test_table_recovery_allows_contained_page_number():
    body = "| Metric | Value |\n| --- | --- |\n| Revenue | 95 |"
    start = body.index("95")

    number = make_element("95", start, start + 2)
    number["id"] = "page-number"

    table = make_element(f"PART II\nItem 8\n{body}")
    table["kind"] = "table"

    pages = [
        {
            "number": 95,
            "content": body,
            "elements": [number, table],
        }
    ]

    prepared, report = prepare_chunking_pages(pages)

    assert report["counts"]["recovered"] == 1
    assert not report["unresolved"]
    assert prepared[0]["elements"][0] == number
    assert prepared[0]["elements"][1]["content"] == body
    assert prepared[0]["elements"][1]["content_start_offset"] == 0


def test_table_recovery_rejects_non_page_number_overlap():
    body = "| Metric | Value |\n| --- | --- |\n| Revenue | 95 |"
    start = body.index("95")

    number = make_element("95", start, start + 2)
    number["id"] = "numeric-content"

    table = make_element(f"PART II\nItem 8\n{body}")
    table["kind"] = "table"

    pages = [
        {
            "number": 71,
            "content": body,
            "elements": [number, table],
        }
    ]

    prepared, report = prepare_chunking_pages(pages)

    assert report["counts"]["unresolved"] == 1
    assert prepared == pages
