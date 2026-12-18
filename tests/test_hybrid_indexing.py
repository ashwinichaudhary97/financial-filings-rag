from unittest.mock import Mock
from uuid import UUID

import numpy as np
import pytest
from langchain_core.documents import Document
from langchain_qdrant import SparseVector
from qdrant_client import QdrantClient, models

from financial_filings_rag.indexing import index_documents, iter_points
from financial_filings_rag.vector_store import ensure_collection


@pytest.fixture
def hybrid_config():
    return {
        "collection_name": "hybrid_test",
        "dense_vector_name": "dense",
        "sparse_vector_name": "bm25",
        "sparse_modifier": "idf",
        "content_payload_key": "page_content",
        "metadata_payload_key": "metadata",
        "embedding_config_version": "v1",
        "sparse_embedding_config_version": "v1",
    }


@pytest.fixture
def dense_config():
    return {
        "config_version": "v1",
        "dimensions": 3,
        "similarity": "cosine",
    }


@pytest.fixture
def sparse_config():
    return {
        "config_version": "v1",
        "requires_idf": True,
    }


@pytest.fixture
def artifacts():
    documents = [
        Document(
            id=str(UUID(int=index + 1)),
            page_content=f"Financial document {index}",
            metadata={"ticker": "AAPL", "fiscal_year": 2025},
        )
        for index in range(3)
    ]

    dense = np.eye(3, dtype=np.float32)

    sparse = [
        SparseVector(
            indices=[index + 10, index + 20],
            values=[1.0, 2.0],
        )
        for index in range(3)
    ]

    return documents, dense, sparse


def test_hybrid_point_construction(hybrid_config, artifacts):
    documents, dense, sparse = artifacts

    points = list(
        iter_points(
            documents,
            dense,
            hybrid_config,
            sparse_vectors=sparse,
        )
    )

    assert len(points) == len(documents)

    for index, point in enumerate(points):
        assert point.id == documents[index].id
        assert set(point.vector) == {"dense", "bm25"}
        assert point.vector["dense"] == dense[index].tolist()
        assert point.vector["bm25"].indices == sparse[index].indices
        assert point.vector["bm25"].values == sparse[index].values

        assert point.payload == {
            "page_content": documents[index].page_content,
            "metadata": documents[index].metadata,
        }


def test_hybrid_collection_and_indexing(
    hybrid_config,
    dense_config,
    sparse_config,
    artifacts,
):
    documents, dense, sparse = artifacts
    client = QdrantClient(":memory:")

    try:
        for _ in range(2):
            ensure_collection(
                client,
                hybrid_config,
                dense_config,
                sparse_config,
            )

        uploaded = index_documents(
            client,
            documents,
            dense,
            hybrid_config,
            batch_size=2,
            sparse_vectors=sparse,
        )

        assert uploaded == 3

        points, _ = client.scroll(
            collection_name=hybrid_config["collection_name"],
            limit=10,
            with_vectors=True,
            with_payload=True,
        )

        assert len(points) == 3

        by_id = {point.id: point for point in points}

        for index, document in enumerate(documents):
            point = by_id[document.id]

            assert point.vector["dense"] == dense[index].tolist()
            assert point.vector["bm25"].indices == sparse[index].indices
            assert point.vector["bm25"].values == sparse[index].values
            assert point.payload["page_content"] == document.page_content
            assert point.payload["metadata"] == document.metadata

    finally:
        client.close()


def test_existing_collection_rejects_missing_sparse_vector(
    hybrid_config,
    dense_config,
    sparse_config,
):
    client = QdrantClient(":memory:")

    try:
        client.create_collection(
            collection_name=hybrid_config["collection_name"],
            vectors_config={
                "dense": models.VectorParams(
                    size=3,
                    distance=models.Distance.COSINE,
                )
            },
        )

        with pytest.raises(ValueError, match="Missing named sparse vector"):
            ensure_collection(
                client,
                hybrid_config,
                dense_config,
                sparse_config,
            )
    finally:
        client.close()


def test_existing_collection_rejects_wrong_sparse_modifier(
    hybrid_config,
    dense_config,
    sparse_config,
):
    client = QdrantClient(":memory:")

    try:
        client.create_collection(
            collection_name=hybrid_config["collection_name"],
            vectors_config={
                "dense": models.VectorParams(
                    size=3,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={"bm25": models.SparseVectorParams()},
        )

        with pytest.raises(ValueError, match="Incompatible sparse modifier"):
            ensure_collection(
                client,
                hybrid_config,
                dense_config,
                sparse_config,
            )
    finally:
        client.close()


@pytest.mark.parametrize(
    "failure",
    ["missing", "count", "invalid", "dense_count"],
)
def test_invalid_inputs_rejected_before_upload(
    hybrid_config,
    artifacts,
    failure,
):
    documents, dense, sparse = artifacts
    client = Mock()

    if failure == "missing":
        sparse = None
    elif failure == "count":
        sparse = sparse[:-1]
    elif failure == "invalid":
        sparse[-1] = SparseVector(indices=[10], values=[-1.0])
    else:
        dense = dense[:-1]

    with pytest.raises(ValueError):
        index_documents(
            client,
            documents,
            dense,
            hybrid_config,
            batch_size=1,
            sparse_vectors=sparse,
        )

    client.upsert.assert_not_called()


def test_dense_only_point_construction(hybrid_config, artifacts):
    documents, dense, _ = artifacts

    del hybrid_config["sparse_vector_name"]

    points = list(iter_points(documents, dense, hybrid_config))

    assert len(points) == len(documents)
    assert all(set(point.vector) == {"dense"} for point in points)


def test_dense_only_rejects_sparse_vectors(hybrid_config, artifacts):
    documents, dense, sparse = artifacts

    del hybrid_config["sparse_vector_name"]

    with pytest.raises(ValueError, match="dense-only"):
        list(
            iter_points(
                documents,
                dense,
                hybrid_config,
                sparse_vectors=sparse,
            )
        )


def test_sparse_configuration_version_mismatch(
    hybrid_config,
    dense_config,
    sparse_config,
):
    client = Mock()
    sparse_config["config_version"] = "incompatible"

    with pytest.raises(ValueError, match="Sparse embedding configuration"):
        ensure_collection(
            client,
            hybrid_config,
            dense_config,
            sparse_config,
        )

    client.create_collection.assert_not_called()


def test_sparse_idf_configuration_mismatch(
    hybrid_config,
    dense_config,
    sparse_config,
):
    client = Mock()
    sparse_config["requires_idf"] = False

    with pytest.raises(ValueError, match="IDF"):
        ensure_collection(
            client,
            hybrid_config,
            dense_config,
            sparse_config,
        )

    client.create_collection.assert_not_called()
