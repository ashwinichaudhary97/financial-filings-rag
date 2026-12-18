"""Cross-encoder relevance scoring and candidate reranking."""

import json
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from torch.nn import Identity


def load_reranking_config(config_path: Path) -> dict:
    """Load the pinned reranking configuration."""
    return json.loads(config_path.read_text(encoding="utf-8-sig"))


def create_reranker(
    config: dict,
    device: str = "cpu",
) -> CrossEncoder:
    """Initialize the configured cross-encoder."""
    if config["activation"] != "identity":
        raise ValueError("Unsupported reranker activation")

    return CrossEncoder(
        config["model_id"],
        revision=config["revision"],
        device=device,
        backend=config["backend"],
        max_length=config["max_sequence_length"],
        activation_fn=Identity(),
        trust_remote_code=False,
    )


def validate_candidates(
    documents: list[Document],
) -> None:
    """Require unique document IDs and nonempty content."""
    ids = [document.id for document in documents]

    if any(not document_id for document_id in ids):
        raise ValueError("Candidate document ID is required")

    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate candidate document IDs")

    if any(not document.page_content.strip() for document in documents):
        raise ValueError("Candidate content must not be empty")


def score_candidates(
    model: CrossEncoder,
    query: str,
    documents: list[Document],
    config: dict,
) -> list[float]:
    """Score each question-passage pair using raw logits."""
    if not query.strip():
        raise ValueError("Query must not be empty")

    validate_candidates(documents)

    batch_size = config["batch_size"]

    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if not documents:
        return []

    pairs = [(query, document.page_content) for document in documents]

    scores = np.asarray(
        model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            activation_fn=Identity(),
            apply_softmax=False,
        )
    )

    if scores.shape != (len(documents),):
        raise ValueError("Unexpected reranker score shape")

    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite reranker scores")

    return [float(score) for score in scores]


def rank_candidates(
    documents: list[Document],
    scores: list[float],
    *,
    top_k: int | None = None,
) -> list[tuple[Document, float]]:
    """Rank candidates by descending score with stable ties."""
    validate_candidates(documents)

    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")

    if len(documents) != len(scores):
        raise ValueError("Candidate and score count mismatch")

    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite reranker scores")

    ranked = sorted(
        zip(documents, scores, strict=True),
        key=lambda item: item[1],
        reverse=True,
    )

    return ranked if top_k is None else ranked[:top_k]


def rerank_candidates(
    model: CrossEncoder,
    query: str,
    documents: list[Document],
    config: dict,
    *,
    top_k: int | None = None,
) -> list[tuple[Document, float]]:
    """Score and rerank a retrieved candidate pool."""
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")

    scores = score_candidates(model, query, documents, config)

    return rank_candidates(
        documents,
        scores,
        top_k=top_k,
    )
