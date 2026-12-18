"""Regression tests for evidence satisfaction semantics."""

from financial_filings_rag.evidence_mapping import evaluate_evidence


def anchor(*chunk_ids):
    return {"matching_chunk_ids": list(chunk_ids)}


def alternative(*anchors):
    return {"anchors": list(anchors)}


def group(*alternatives):
    return {"alternatives": list(alternatives)}


def question(*groups):
    return {
        "answerability": "answerable",
        "evidence_groups": list(groups),
    }


def test_multiple_chunks_can_satisfy_one_group():
    mapping = question(group(alternative(anchor("a"), anchor("b"))))

    result = evaluate_evidence(mapping, {"a", "b"})

    assert result["complete"] is True
    assert result["matched_anchors"] == 2


def test_missing_required_anchor_prevents_completion():
    mapping = question(group(alternative(anchor("a"), anchor("b"))))

    result = evaluate_evidence(mapping, {"a"})

    assert result["complete"] is False
    assert result["matched_anchors"] == 1


def test_any_complete_alternative_satisfies_group():
    mapping = question(
        group(
            alternative(anchor("a"), anchor("b")),
            alternative(anchor("c")),
        )
    )

    assert evaluate_evidence(mapping, {"c"})["complete"] is True


def test_all_groups_are_required():
    mapping = question(
        group(alternative(anchor("a"))),
        group(alternative(anchor("b"))),
    )

    result = evaluate_evidence(mapping, {"a"})

    assert result["complete"] is False
    assert result["satisfied_groups"] == 1
    assert result["total_groups"] == 2


def test_unmapped_anchor_fails_full_coverage():
    mapping = question(group(alternative(anchor())))

    assert evaluate_evidence(mapping)["complete"] is False


def test_empty_retrieval_does_not_use_full_collection():
    mapping = question(group(alternative(anchor("a"))))

    assert evaluate_evidence(mapping)["complete"] is True
    assert evaluate_evidence(mapping, set())["complete"] is False


def test_unanswerable_question_is_excluded():
    mapping = {
        "answerability": "unanswerable",
        "evidence_groups": [],
    }

    result = evaluate_evidence(mapping)

    assert result["complete"] is None
    assert result["total_groups"] == 0
    assert result["total_anchors"] == 0
