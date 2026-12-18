"""Evidence-based ranked retrieval metrics."""

from statistics import mean

import numpy as np

from financial_filings_rag.evidence_mapping import evaluate_evidence


def score_ranked_results(
    mapping: dict,
    ranked_ids: list[str],
    cutoffs: list[int],
) -> dict:
    """Score ranked chunks against annotated evidence."""
    if len(ranked_ids) != len(set(ranked_ids)):
        raise ValueError("Duplicate retrieved chunk identifiers")

    if mapping["answerability"] == "unanswerable":
        return {}

    relevant_ids = {
        chunk_id
        for group in mapping["evidence_groups"]
        for alternative in group["alternatives"]
        for anchor in alternative["anchors"]
        for chunk_id in anchor["matching_chunk_ids"]
    }

    metrics = {}

    for k in cutoffs:
        top_ids = ranked_ids[:k]

        evidence = evaluate_evidence(
            mapping,
            set(top_ids),
        )

        first_rank = next(
            (
                rank
                for rank, chunk_id in enumerate(top_ids, 1)
                if chunk_id in relevant_ids
            ),
            None,
        )

        metrics[str(k)] = {
            "evidence_recall": (
                evidence["satisfied_groups"] / evidence["total_groups"]
            ),
            "complete_evidence": evidence["complete"],
            "reciprocal_rank": (1.0 / first_rank if first_rank else 0.0),
        }

    return metrics


def aggregate_results(
    results: list[dict],
    cutoffs: list[int],
) -> dict:
    """Aggregate question-level retrieval metrics."""
    answerable = [result for result in results if result["metrics"]]

    if not answerable:
        raise ValueError("No answerable evaluation questions")

    summary = {}

    for k in cutoffs:
        scores = [result["metrics"][str(k)] for result in answerable]

        summary[str(k)] = {
            "evidence_recall": mean(score["evidence_recall"] for score in scores),
            "complete_evidence_rate": mean(
                score["complete_evidence"] for score in scores
            ),
            "mrr": mean(score["reciprocal_rank"] for score in scores),
        }

    latencies = [result["latency_seconds"] for result in results]

    return {
        "question_count": len(results),
        "answerable_count": len(answerable),
        "metrics": summary,
        "latency_seconds": {
            "median": float(np.median(latencies)),
            "p95": float(np.percentile(latencies, 95)),
        },
    }
