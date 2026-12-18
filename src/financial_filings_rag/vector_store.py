"""Qdrant collection configuration and management."""

import json
import os
from pathlib import Path

from qdrant_client import QdrantClient, models


def load_qdrant_config(config_path: Path) -> dict:
    return json.loads(config_path.read_text(encoding="utf-8-sig"))


def create_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=os.environ["QDRANT_URL"],
        api_key=os.environ["QDRANT_API_KEY"],
        timeout=30,
        check_compatibility=True,
    )


def ensure_collection(
    client: QdrantClient,
    config: dict,
    embedding_config: dict,
    sparse_config: dict | None = None,
) -> None:
    if config["embedding_config_version"] != embedding_config["config_version"]:
        raise ValueError("Embedding configuration version mismatch")

    name = config["collection_name"]
    vector_name = config["dense_vector_name"]
    sparse_name = config.get("sparse_vector_name")

    expected = models.VectorParams(
        size=embedding_config["dimensions"],
        distance=models.Distance(embedding_config["similarity"].capitalize()),
    )

    sparse_vectors_config = None

    if sparse_name is not None:
        if sparse_config is None:
            raise ValueError("Sparse embedding configuration is required")

        if not sparse_name or sparse_name == vector_name:
            raise ValueError("Invalid sparse vector name")

        if config["sparse_embedding_config_version"] != sparse_config["config_version"]:
            raise ValueError("Sparse embedding configuration version mismatch")

        modifier = models.Modifier(config["sparse_modifier"])

        if sparse_config["requires_idf"] != (modifier == models.Modifier.IDF):
            raise ValueError("Incompatible sparse IDF configuration")

        sparse_vectors_config = {
            sparse_name: models.SparseVectorParams(modifier=modifier)
        }

    elif sparse_config is not None:
        raise ValueError("Sparse configuration supplied for dense-only collection")

    if not client.collection_exists(name):
        options = {}

        if sparse_vectors_config is not None:
            options["sparse_vectors_config"] = sparse_vectors_config

        created = client.create_collection(
            collection_name=name,
            vectors_config={vector_name: expected},
            **options,
        )

        if not created:
            raise RuntimeError(f"Collection creation failed: {name}")

        print(f"Created collection: {name}")
    else:
        print(f"Existing collection: {name}")

    info = client.get_collection(name)
    vectors = info.config.params.vectors

    if not isinstance(vectors, dict) or vector_name not in vectors:
        raise ValueError(f"Missing named vector: {vector_name}")

    actual = vectors[vector_name]

    if actual.size != expected.size or actual.distance != expected.distance:
        raise ValueError(f"Incompatible vector configuration: {name}")

    if sparse_vectors_config is not None:
        actual_sparse = info.config.params.sparse_vectors

        if not actual_sparse or sparse_name not in actual_sparse:
            raise ValueError(f"Missing named sparse vector: {sparse_name}")

        if (
            actual_sparse[sparse_name].modifier
            != sparse_vectors_config[sparse_name].modifier
        ):
            raise ValueError(f"Incompatible sparse modifier: {name}")

        print(f"Sparse vector name: {sparse_name}")
        print(f"Sparse modifier: {actual_sparse[sparse_name].modifier.value}")

    print(f"Vector name: {vector_name}")
    print(f"Dimensions: {actual.size}")
    print(f"Distance: {actual.distance.value}")
    print("Collection configuration: PASSED")
