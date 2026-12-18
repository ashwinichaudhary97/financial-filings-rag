"""Regression tests for evidence-based retrieval metrics."""

import pytest

from financial_filings_rag.retrieval_metrics import (
    aggregate_results,
    score_ranked_results,
)


@pytest.fixture
def mapping():
    return {
        "answerability": "answerable",
        "evidence_groups": [
            {
                "group_id": "G1",
                "alternatives": [
                    {
                        "anchors": [
                            {"matching_chunk_ids": ["a"]},
                            {"matching_chunk_ids": ["b"]},
                        ]
                    },
                    {"anchors": [{"matching_chunk_ids": ["c"]}]},
                ],
            },
            {
                "group_id": "G2",
                "alternatives": [{"anchors": [{"matching_chunk_ids": ["d"]}]}],
            },
        ],
    }


def test_partial_and_complete_evidence(mapping):
    scores = score_ranked_results(mapping, ["a", "b", "d"], [1, 2, 3])

    assert scores["1"]["evidence_recall"] == 0.0
    assert scores["1"]["reciprocal_rank"] == 1.0
    assert scores["2"]["evidence_recall"] == 0.5
    assert not scores["2"]["complete_evidence"]
    assert scores["3"]["evidence_recall"] == 1.0
    assert scores["3"]["complete_evidence"]


def test_alternative_evidence(mapping):
    scores = score_ranked_results(mapping, ["c", "d"], [2])

    assert scores["2"]["complete_evidence"]


def test_reciprocal_rank(mapping):
    scores = score_ranked_results(mapping, ["irrelevant", "c"], [1, 2])

    assert scores["1"]["reciprocal_rank"] == 0.0
    assert scores["2"]["reciprocal_rank"] == 0.5


def test_no_relevant_results(mapping):
    scores = score_ranked_results(mapping, ["irrelevant"], [5])

    assert scores["5"]["evidence_recall"] == 0.0
    assert scores["5"]["reciprocal_rank"] == 0.0
    assert not scores["5"]["complete_evidence"]


def test_duplicate_results_rejected(mapping):
    with pytest.raises(ValueError, match="Duplicate"):
        score_ranked_results(mapping, ["a", "a"], [2])


def test_unanswerable_excluded():
    scores = score_ranked_results(
        {"answerability": "unanswerable"},
        ["a"],
        [1],
    )

    assert scores == {}


def test_aggregate_metrics(mapping):
    results = [
        {
            "metrics": score_ranked_results(mapping, ["c", "d"], [2]),
            "latency_seconds": 0.1,
        },
        {
            "metrics": score_ranked_results(mapping, ["irrelevant", "c"], [2]),
            "latency_seconds": 0.2,
        },
        {
            "metrics": {},
            "latency_seconds": 0.3,
        },
    ]

    summary = aggregate_results(results, [2])

    assert summary["question_count"] == 3
    assert summary["answerable_count"] == 2
    assert summary["metrics"]["2"]["evidence_recall"] == 0.75
    assert summary["metrics"]["2"]["complete_evidence_rate"] == 0.5
    assert summary["metrics"]["2"]["mrr"] == 0.75
    assert summary["latency_seconds"]["median"] == pytest.approx(0.2)
