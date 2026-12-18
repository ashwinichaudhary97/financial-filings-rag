"""Regression tests for native SEC2MD nullable element offsets."""

import pytest

from financial_filings_rag.evaluation import CandidateAnchor, resolve_anchor
from financial_filings_rag.storage import validate_pages


def make_page(start=None, end=None):
    return {
        "number": 1,
        "content": "Revenue increased.",
        "elements": [
            {
                "id": "element-1",
                "content": "PART I\n\nItem 1\n\nRevenue increased.",
                "content_start_offset": start,
                "content_end_offset": end,
            }
        ],
    }


def test_accept_native_unaligned_element():
    validate_pages([make_page()])


@pytest.mark.parametrize(
    ("start", "end"),
    [(None, 18), (0, None)],
)
def test_reject_incomplete_offsets(start, end):
    with pytest.raises(ValueError, match="Incomplete offsets"):
        validate_pages([make_page(start, end)])


def test_reject_duplicate_unaligned_element_id():
    page = make_page()
    page["elements"].append(page["elements"][0].copy())

    with pytest.raises(ValueError, match="duplicate element ID"):
        validate_pages([page])


def test_reject_assigned_offset_content_mismatch():
    with pytest.raises(ValueError, match="Offset content mismatch"):
        validate_pages([make_page(0, 18)])


def test_resolve_anchor_without_aligned_element():
    accession = "0000950170-23-035122"

    corpus = {
        accession: {
            "pages": [make_page()],
        }
    }

    anchor = CandidateAnchor(
        accession_number=accession,
        page_number=1,
        evidence_text="Revenue increased.",
    )

    resolved = resolve_anchor(anchor, corpus)

    assert resolved.start_offset == 0
    assert resolved.end_offset == 18
    assert resolved.element_id is None
