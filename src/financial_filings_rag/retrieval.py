"""Dense retrieval with optional filing metadata filters."""

from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models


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
