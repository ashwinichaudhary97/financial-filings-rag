"""Run reproducible dense retrieval experiments."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from financial_filings_rag.evaluation import ValidatedQuestion
from financial_filings_rag.evidence_mapping import store_evidence_mapping
from financial_filings_rag.query_metadata import (
    build_company_catalog,
    extract_query_metadata,
)
from financial_filings_rag.retrieval import build_metadata_filter
from financial_filings_rag.retrieval_metrics import (
    aggregate_results,
    score_ranked_results,
)


def load_evaluation_inputs(
    dataset_path: Path,
    chunk_dir: Path,
    mapping_path: Path,
) -> tuple[list, dict]:
    """Load questions and verify evidence mapping freshness."""
    store_evidence_mapping(
        dataset_path,
        chunk_dir,
        mapping_path,
    )

    questions = [
        ValidatedQuestion.model_validate_json(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))

    if mapping["dataset_sha256"] != sha256(dataset_path.read_bytes()).hexdigest():
        raise ValueError("Dataset identity mismatch")

    mappings = {item["question_id"]: item for item in mapping["questions"]}

    if set(mappings) != {question.question_id for question in questions}:
        raise ValueError("Question and mapping identities differ")

    return questions, mappings


def run_dense_experiments(
    store,
    documents: list,
    questions: list,
    mappings: dict,
    qdrant_config: dict,
    cutoffs: list[int],
) -> dict:
    """Compare unfiltered and metadata-filtered dense retrieval."""
    catalog = build_company_catalog(documents)
    valid_ids = {document.id for document in documents}

    experiments = {
        "E01": [],
        "E02": [],
    }

    for index, question in enumerate(questions):
        metadata = extract_query_metadata(
            question.question,
            catalog,
        )

        metadata_filter = build_metadata_filter(
            qdrant_config,
            ticker=metadata["ticker"],
            fiscal_years=metadata["fiscal_years"],
        )

        configurations = [
            ("E01", None),
            ("E02", metadata_filter),
        ]

        if index % 2:
            configurations.reverse()

        for experiment_id, query_filter in configurations:
            start = perf_counter()

            results = store.similarity_search_with_score(
                question.question,
                k=max(cutoffs),
                filter=query_filter,
            )

            elapsed = perf_counter() - start

            retrieved = [
                {
                    "chunk_id": str(document.metadata["_id"]),
                    "score": float(score),
                    "ticker": document.metadata["ticker"],
                    "fiscal_year": document.metadata["fiscal_year"],
                    "pages": document.metadata["pages"],
                    "embedding_token_count": document.metadata["embedding_token_count"],
                }
                for document, score in results
            ]

            ranked_ids = [item["chunk_id"] for item in retrieved]

            if not set(ranked_ids) <= valid_ids:
                raise ValueError("Retrieved unknown chunk identifiers")

            metrics = score_ranked_results(
                mappings[question.question_id],
                ranked_ids,
                cutoffs,
            )

            experiments[experiment_id].append(
                {
                    "question_id": question.question_id,
                    "question": question.question,
                    "answerability": question.answerability,
                    "metadata_filter": (
                        query_filter.model_dump(mode="json")
                        if query_filter is not None
                        else None
                    ),
                    "latency_seconds": elapsed,
                    "retrieved": retrieved,
                    "metrics": metrics,
                }
            )

            print(
                f"{experiment_id} | {question.question_id} | "
                f"{len(retrieved)} results | {elapsed:.3f}s"
            )

    return {
        experiment_id: {
            "summary": aggregate_results(results, cutoffs),
            "questions": results,
        }
        for experiment_id, results in experiments.items()
    }
