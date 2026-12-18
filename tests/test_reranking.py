"""Tests for cross-encoder scoring and ranking."""

from unittest.mock import Mock

import numpy as np
import pytest
from langchain_core.documents import Document
from torch.nn import Identity

from financial_filings_rag.reranking import (
    rank_candidates,
    rerank_candidates,
    score_candidates,
)


@pytest.fixture
def documents():
    return [
        Document(
            id="a",
            page_content="Revenue was $100 million.",
            metadata={"ticker": "MSFT"},
        ),
        Document(
            id="b",
            page_content="Operating income was $20 million.",
            metadata={"ticker": "MSFT"},
        ),
        Document(
            id="c",
            page_content="Research expenses were $5 million.",
            metadata={"ticker": "MSFT"},
        ),
    ]


@pytest.fixture
def config():
    return {"batch_size": 8}


def test_score_candidates(documents, config):
    model = Mock()
    model.predict.return_value = np.array([1.0, 5.0, -2.0])

    scores = score_candidates(model, "Operating income?", documents, config)

    assert scores == [1.0, 5.0, -2.0]

    args, kwargs = model.predict.call_args

    assert args[0] == [
        ("Operating income?", document.page_content) for document in documents
    ]
    assert kwargs["batch_size"] == 8
    assert kwargs["apply_softmax"] is False
    assert isinstance(kwargs["activation_fn"], Identity)


def test_descending_ranking(documents):
    ranked = rank_candidates(documents, [1.0, 5.0, -2.0])

    assert [doc.id for doc, _ in ranked] == ["b", "a", "c"]


def test_stable_ties(documents):
    ranked = rank_candidates(documents, [2.0, 2.0, 1.0])

    assert [doc.id for doc, _ in ranked] == ["a", "b", "c"]


def test_top_k(documents):
    ranked = rank_candidates(documents, [1.0, 5.0, -2.0], top_k=2)

    assert [doc.id for doc, _ in ranked] == ["b", "a"]


def test_top_k_exceeds_candidates(documents):
    ranked = rank_candidates(documents, [1.0, 5.0, -2.0], top_k=10)

    assert len(ranked) == 3


def test_document_preservation(documents):
    original = [document.model_dump() for document in documents]

    ranked = rank_candidates(documents, [1.0, 5.0, -2.0])

    assert ranked[0][0] is documents[1]
    assert [document.model_dump() for document in documents] == original


def test_empty_candidates(config):
    model = Mock()

    assert score_candidates(model, "Revenue?", [], config) == []

    assert rank_candidates([], []) == []

    model.predict.assert_not_called()


def test_empty_query(documents, config):
    with pytest.raises(ValueError, match="Query"):
        score_candidates(Mock(), "  ", documents, config)


def test_duplicate_ids(documents, config):
    candidates = [documents[0], documents[0]]

    with pytest.raises(ValueError, match="Duplicate"):
        score_candidates(Mock(), "Revenue?", candidates, config)


def test_missing_id(config):
    candidates = [Document(page_content="Revenue information")]

    with pytest.raises(ValueError, match="ID"):
        score_candidates(Mock(), "Revenue?", candidates, config)


def test_empty_content(config):
    candidates = [Document(id="a", page_content=" ")]

    with pytest.raises(ValueError, match="content"):
        score_candidates(Mock(), "Revenue?", candidates, config)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_nonfinite_scores(documents, config, invalid):
    model = Mock()
    model.predict.return_value = np.array([1.0, invalid, 2.0])

    with pytest.raises(ValueError, match="Nonfinite"):
        score_candidates(model, "Revenue?", documents, config)


def test_invalid_score_shape(documents, config):
    model = Mock()
    model.predict.return_value = np.ones((3, 1))

    with pytest.raises(ValueError, match="shape"):
        score_candidates(model, "Revenue?", documents, config)


def test_score_count_mismatch(documents):
    with pytest.raises(ValueError, match="count"):
        rank_candidates(documents, [1.0])


@pytest.mark.parametrize("top_k", [0, -1])
def test_invalid_top_k(documents, top_k):
    with pytest.raises(ValueError, match="top_k"):
        rank_candidates(
            documents,
            [1.0, 2.0, 3.0],
            top_k=top_k,
        )


def test_invalid_batch_size(documents):
    with pytest.raises(ValueError, match="Batch size"):
        score_candidates(
            Mock(),
            "Revenue?",
            documents,
            {"batch_size": 0},
        )


def test_rerank_candidates(documents, config):
    model = Mock()
    model.predict.return_value = np.array([1.0, 5.0, -2.0])

    ranked = rerank_candidates(
        model,
        "Operating income?",
        documents,
        config,
        top_k=1,
    )

    assert ranked == [(documents[1], 5.0)]
    model.predict.assert_called_once()
