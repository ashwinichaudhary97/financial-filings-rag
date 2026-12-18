"""Dense, sparse and hybrid retrieval with metadata filters."""

import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import (
    QdrantVectorStore,
    RetrievalMode,
    SparseEmbeddings,
)
from qdrant_client import QdrantClient, models

from financial_filings_rag.sparse_artifacts import validate_sparse_vector


def create_vector_store(
    client: QdrantClient,
    embeddings: Embeddings,
    config: dict,
) -> QdrantVectorStore:
    """Connect the embedding model to the configured collection."""
    return QdrantVectorStore(
        client=client,
        collection_name=config["collection_name"],
        embedding=embeddings,
        vector_name=config["dense_vector_name"],
        content_payload_key=config["content_payload_key"],
        metadata_payload_key=config["metadata_payload_key"],
        distance=models.Distance.COSINE,
    )


def ensure_payload_indexes(
    client: QdrantClient,
    config: dict,
) -> None:
    """Create indexes for supported metadata filters."""
    prefix = config["metadata_payload_key"]

    fields = {
        f"{prefix}.ticker": models.PayloadSchemaType.KEYWORD,
        f"{prefix}.fiscal_year": models.PayloadSchemaType.INTEGER,
    }

    existing = client.get_collection(config["collection_name"]).payload_schema

    for field, schema in fields.items():
        if field in existing:
            if existing[field].data_type != schema:
                raise ValueError(f"Incompatible payload index: {field}")
            continue

        client.create_payload_index(
            collection_name=config["collection_name"],
            field_name=field,
            field_schema=schema,
            wait=True,
        )


def build_metadata_filter(
    config: dict,
    ticker: str | None = None,
    fiscal_years: list[int] | None = None,
) -> models.Filter | None:
    """Build optional company and filing-year constraints."""
    prefix = config["metadata_payload_key"]
    conditions = []

    if ticker is not None:
        conditions.append(
            models.FieldCondition(
                key=f"{prefix}.ticker",
                match=models.MatchValue(value=ticker.upper()),
            )
        )

    if fiscal_years is not None:
        if not fiscal_years:
            raise ValueError("Fiscal years must not be empty")

        conditions.append(
            models.FieldCondition(
                key=f"{prefix}.fiscal_year",
                match=models.MatchAny(any=fiscal_years),
            )
        )

    return models.Filter(must=conditions) if conditions else None


def load_retrieval_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scored_point_to_document(
    point: models.ScoredPoint,
    config: dict,
) -> Document:
    payload = point.payload

    if payload is None:
        raise ValueError("Retrieved point has no payload")

    content = payload[config["content_payload_key"]]
    metadata = dict(payload[config["metadata_payload_key"]])

    metadata["_id"] = point.id
    metadata["_collection_name"] = config["collection_name"]

    return Document(
        page_content=content,
        metadata=metadata,
    )


def retrieve_with_score(
    client: QdrantClient,
    query: str,
    mode: RetrievalMode,
    qdrant_config: dict,
    retrieval_config: dict,
    *,
    dense_embeddings: Embeddings | None = None,
    sparse_embeddings: SparseEmbeddings | None = None,
    metadata_filter: models.Filter | None = None,
    k: int | None = None,
) -> list[tuple[Document, float]]:
    if mode not in (
        RetrievalMode.DENSE,
        RetrievalMode.SPARSE,
        RetrievalMode.HYBRID,
    ):
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    if not query.strip():
        raise ValueError("Query must not be empty")

    limit = retrieval_config["result_limit"] if k is None else k

    if limit <= 0:
        raise ValueError("Result limit must be positive")

    if mode == RetrievalMode.HYBRID:
        if retrieval_config["fusion"] != "rrf":
            raise ValueError("Unsupported hybrid fusion")

        if (
            min(
                retrieval_config["dense_prefetch_limit"],
                retrieval_config["sparse_prefetch_limit"],
            )
            < limit
        ):
            raise ValueError("Prefetch limits must cover the result limit")

        if retrieval_config["empty_sparse_query_policy"] != "dense_fallback":
            raise ValueError("Unsupported empty sparse query policy")

    dense_query = None
    sparse_query = None

    if mode in (RetrievalMode.DENSE, RetrievalMode.HYBRID):
        if dense_embeddings is None:
            raise ValueError("Dense embeddings are required")

        dense_query = dense_embeddings.embed_query(query)

    if mode in (RetrievalMode.SPARSE, RetrievalMode.HYBRID):
        if sparse_embeddings is None:
            raise ValueError("Sparse embeddings are required")

        vector = sparse_embeddings.embed_query(query)

        if vector.indices or vector.values:
            validate_sparse_vector(vector)

            sparse_query = models.SparseVector(
                indices=vector.indices,
                values=vector.values,
            )

    options = {
        "collection_name": qdrant_config["collection_name"],
        "query_filter": metadata_filter,
        "limit": limit,
        "with_payload": True,
        "with_vectors": False,
    }

    if mode == RetrievalMode.SPARSE:
        if sparse_query is None:
            return []

        response = client.query_points(
            query=sparse_query,
            using=qdrant_config["sparse_vector_name"],
            **options,
        )

    elif mode == RetrievalMode.DENSE or sparse_query is None:
        response = client.query_points(
            query=dense_query,
            using=qdrant_config["dense_vector_name"],
            **options,
        )

    else:
        response = client.query_points(
            prefetch=[
                models.Prefetch(
                    using=qdrant_config["dense_vector_name"],
                    query=dense_query,
                    filter=metadata_filter,
                    limit=retrieval_config["dense_prefetch_limit"],
                ),
                models.Prefetch(
                    using=qdrant_config["sparse_vector_name"],
                    query=sparse_query,
                    filter=metadata_filter,
                    limit=retrieval_config["sparse_prefetch_limit"],
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            **options,
        )

    return [
        (scored_point_to_document(point, qdrant_config), point.score)
        for point in response.points
    ]
