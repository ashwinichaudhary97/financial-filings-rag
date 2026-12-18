from unittest.mock import Mock

import pytest
from langchain_qdrant import RetrievalMode, SparseVector
from qdrant_client import models

from financial_filings_rag.retrieval import (
    build_metadata_filter,
    retrieve_with_score,
)


@pytest.fixture
def arguments():
    client = Mock()

    client.query_points.return_value.points = [
        models.ScoredPoint(
            id=1,
            version=0,
            score=0.75,
            payload={
                "page_content": "Financial evidence",
                "metadata": {
                    "ticker": "MSFT",
                    "fiscal_year": 2024,
                },
            },
        )
    ]

    dense = Mock()
    dense.embed_query.return_value = [1.0, 0.0, 0.0]

    sparse = Mock()
    sparse.embed_query.return_value = SparseVector(
        indices=[100, 200],
        values=[1.0, 1.0],
    )

    return {
        "client": client,
        "query": "Operating income",
        "qdrant_config": {
            "collection_name": "hybrid_test",
            "dense_vector_name": "dense",
            "sparse_vector_name": "bm25",
            "content_payload_key": "page_content",
            "metadata_payload_key": "metadata",
        },
        "retrieval_config": {
            "fusion": "rrf",
            "dense_prefetch_limit": 50,
            "sparse_prefetch_limit": 50,
            "result_limit": 20,
            "empty_sparse_query_policy": "dense_fallback",
        },
        "dense_embeddings": dense,
        "sparse_embeddings": sparse,
    }


def test_dense_retrieval(arguments):
    results = retrieve_with_score(
        mode=RetrievalMode.DENSE,
        **arguments,
    )

    request = arguments["client"].query_points.call_args.kwargs

    assert request["using"] == "dense"
    assert request["query"] == [1.0, 0.0, 0.0]
    assert request["limit"] == 20

    arguments["sparse_embeddings"].embed_query.assert_not_called()

    document, score = results[0]

    assert document.page_content == "Financial evidence"
    assert document.metadata["_id"] == 1
    assert document.metadata["_collection_name"] == "hybrid_test"
    assert document.metadata["ticker"] == "MSFT"
    assert score == 0.75


def test_sparse_retrieval(arguments):
    retrieve_with_score(
        mode=RetrievalMode.SPARSE,
        **arguments,
    )

    request = arguments["client"].query_points.call_args.kwargs

    assert request["using"] == "bm25"
    assert isinstance(request["query"], models.SparseVector)
    assert request["query"].indices == [100, 200]
    assert request["query"].values == [1.0, 1.0]

    arguments["dense_embeddings"].embed_query.assert_not_called()


@pytest.mark.parametrize("filtered", [False, True])
def test_hybrid_retrieval(arguments, filtered):
    metadata_filter = (
        build_metadata_filter(
            arguments["qdrant_config"],
            ticker="MSFT",
            fiscal_years=[2024, 2025],
        )
        if filtered
        else None
    )

    retrieve_with_score(
        mode=RetrievalMode.HYBRID,
        metadata_filter=metadata_filter,
        **arguments,
    )

    request = arguments["client"].query_points.call_args.kwargs

    assert request["limit"] == 20
    assert request["query"].fusion == models.Fusion.RRF
    assert request["query_filter"] == metadata_filter
    assert request["with_payload"] is True
    assert request["with_vectors"] is False

    dense, sparse = request["prefetch"]

    assert dense.using == "dense"
    assert sparse.using == "bm25"

    assert dense.limit == 50
    assert sparse.limit == 50

    assert dense.filter == metadata_filter
    assert sparse.filter == metadata_filter


def test_independent_prefetch_depths(arguments):
    arguments["retrieval_config"]["dense_prefetch_limit"] = 40
    arguments["retrieval_config"]["sparse_prefetch_limit"] = 60

    retrieve_with_score(
        mode=RetrievalMode.HYBRID,
        k=10,
        **arguments,
    )

    request = arguments["client"].query_points.call_args.kwargs

    assert request["limit"] == 10
    assert request["prefetch"][0].limit == 40
    assert request["prefetch"][1].limit == 60


def test_empty_sparse_query(arguments):
    arguments["sparse_embeddings"].embed_query.return_value = SparseVector(
        indices=[],
        values=[],
    )

    assert (
        retrieve_with_score(
            mode=RetrievalMode.SPARSE,
            **arguments,
        )
        == []
    )

    arguments["client"].query_points.assert_not_called()


def test_hybrid_empty_sparse_fallback(arguments):
    arguments["sparse_embeddings"].embed_query.return_value = SparseVector(
        indices=[],
        values=[],
    )

    retrieve_with_score(
        mode=RetrievalMode.HYBRID,
        **arguments,
    )

    request = arguments["client"].query_points.call_args.kwargs

    assert request["using"] == "dense"
    assert "prefetch" not in request


def test_invalid_prefetch_limit(arguments):
    arguments["retrieval_config"]["dense_prefetch_limit"] = 10

    with pytest.raises(ValueError, match="Prefetch"):
        retrieve_with_score(
            mode=RetrievalMode.HYBRID,
            **arguments,
        )

    arguments["client"].query_points.assert_not_called()


@pytest.mark.parametrize("limit", [0, -1])
def test_invalid_result_limit(arguments, limit):
    with pytest.raises(ValueError, match="positive"):
        retrieve_with_score(
            mode=RetrievalMode.DENSE,
            k=limit,
            **arguments,
        )


def test_blank_query(arguments):
    arguments["query"] = "   "

    with pytest.raises(ValueError, match="empty"):
        retrieve_with_score(
            mode=RetrievalMode.DENSE,
            **arguments,
        )


@pytest.mark.parametrize(
    ("mode", "encoder"),
    [
        (RetrievalMode.DENSE, "dense_embeddings"),
        (RetrievalMode.SPARSE, "sparse_embeddings"),
    ],
)
def test_missing_encoder(arguments, mode, encoder):
    arguments[encoder] = None

    with pytest.raises(ValueError, match="required"):
        retrieve_with_score(
            mode=mode,
            **arguments,
        )

    arguments["client"].query_points.assert_not_called()


def test_invalid_sparse_weights(arguments):
    arguments["sparse_embeddings"].embed_query.return_value = SparseVector(
        indices=[100],
        values=[-1.0],
    )

    with pytest.raises(ValueError, match="invalid weights"):
        retrieve_with_score(
            mode=RetrievalMode.SPARSE,
            **arguments,
        )

    arguments["client"].query_points.assert_not_called()
