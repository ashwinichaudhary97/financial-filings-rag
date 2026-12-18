"""Run reproducible retrieval experiments."""

import json
import math
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from langchain_qdrant import RetrievalMode

from financial_filings_rag.evaluation import ValidatedQuestion
from financial_filings_rag.evidence_mapping import store_evidence_mapping
from financial_filings_rag.query_metadata import (
    build_company_catalog,
    extract_query_metadata,
)
from financial_filings_rag.retrieval import (
    build_metadata_filter,
    retrieve_with_score,
)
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


DENSE_EXPERIMENTS = (
    ("E01", RetrievalMode.DENSE, False),
    ("E02", RetrievalMode.DENSE, True),
)

HYBRID_EXPERIMENTS = (
    *DENSE_EXPERIMENTS,
    ("E03", RetrievalMode.SPARSE, False),
    ("E04", RetrievalMode.SPARSE, True),
    ("E05", RetrievalMode.HYBRID, False),
    ("E06", RetrievalMode.HYBRID, True),
)


def get_experiment_definitions(
    configurations: tuple = HYBRID_EXPERIMENTS,
) -> dict:
    return {
        experiment_id: {
            "retrieval_mode": mode.value,
            "metadata_filtering": filtered,
        }
        for experiment_id, mode, filtered in configurations
    }


def run_retrieval_experiments(
    retrieve: Callable,
    configurations: tuple,
    documents: list,
    questions: list,
    mappings: dict,
    qdrant_config: dict,
    cutoffs: list[int],
) -> dict:
    """Evaluate retrieval configurations with shared scoring."""
    if not cutoffs or any(k <= 0 for k in cutoffs):
        raise ValueError("Cutoffs must be positive")

    if not configurations:
        raise ValueError("No experiment configurations")

    catalog = build_company_catalog(documents)
    valid_ids = {str(document.id) for document in documents}

    experiments = {experiment_id: [] for experiment_id, _, _ in configurations}

    if len(experiments) != len(configurations):
        raise ValueError("Duplicate experiment identifiers")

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

        rotation = index % len(configurations)

        ordered = configurations[rotation:] + configurations[:rotation]

        for position, configuration in enumerate(ordered, 1):
            experiment_id, mode, filtered = configuration

            query_filter = metadata_filter if filtered else None

            start = perf_counter()

            results = retrieve(
                question.question,
                mode,
                max(cutoffs),
                query_filter,
            )

            elapsed = perf_counter() - start

            if len(results) > max(cutoffs):
                raise ValueError("Retrieved too many results")

            retrieved = []

            for rank, (document, score) in enumerate(results, 1):
                item = document.metadata

                if not math.isfinite(score):
                    raise ValueError("Nonfinite retrieval score")

                if filtered:
                    ticker = metadata["ticker"]
                    years = metadata["fiscal_years"]

                    if ticker is not None and item["ticker"] != ticker:
                        raise ValueError("Retrieved ticker violates filter")

                    if years is not None and item["fiscal_year"] not in years:
                        raise ValueError("Retrieved fiscal year violates filter")

                retrieved.append(
                    {
                        "rank": rank,
                        "chunk_id": str(item["_id"]),
                        "score": float(score),
                        "ticker": item["ticker"],
                        "fiscal_year": item["fiscal_year"],
                        "pages": item["pages"],
                        "embedding_token_count": item["embedding_token_count"],
                    }
                )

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
                    "execution_position": position,
                    "latency_seconds": elapsed,
                    "result_count": len(retrieved),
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


def run_dense_experiments(
    store,
    documents: list,
    questions: list,
    mappings: dict,
    qdrant_config: dict,
    cutoffs: list[int],
) -> dict:
    """Compare unfiltered and metadata-filtered dense retrieval."""

    def retrieve(query, mode, k, query_filter):
        return store.similarity_search_with_score(
            query,
            k=k,
            filter=query_filter,
        )

    return run_retrieval_experiments(
        retrieve=retrieve,
        configurations=DENSE_EXPERIMENTS,
        documents=documents,
        questions=questions,
        mappings=mappings,
        qdrant_config=qdrant_config,
        cutoffs=cutoffs,
    )


def run_hybrid_experiments(
    client,
    dense_embeddings,
    sparse_embeddings,
    documents: list,
    questions: list,
    mappings: dict,
    qdrant_config: dict,
    retrieval_config: dict,
) -> dict:
    """Compare dense, sparse and hybrid retrieval."""
    cutoffs = retrieval_config["evaluation_cutoffs"]

    if not cutoffs or max(cutoffs) != retrieval_config["result_limit"]:
        raise ValueError("Evaluation depth and result limit mismatch")

    def retrieve(query, mode, k, query_filter):
        return retrieve_with_score(
            client=client,
            query=query,
            mode=mode,
            qdrant_config=qdrant_config,
            retrieval_config=retrieval_config,
            dense_embeddings=dense_embeddings,
            sparse_embeddings=sparse_embeddings,
            metadata_filter=query_filter,
            k=k,
        )

    return run_retrieval_experiments(
        retrieve=retrieve,
        configurations=HYBRID_EXPERIMENTS,
        documents=documents,
        questions=questions,
        mappings=mappings,
        qdrant_config=qdrant_config,
        cutoffs=cutoffs,
    )
