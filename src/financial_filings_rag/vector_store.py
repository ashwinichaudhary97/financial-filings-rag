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
) -> None:
    if config["embedding_config_version"] != embedding_config["config_version"]:
        raise ValueError("Embedding configuration version mismatch")

    name = config["collection_name"]
    vector_name = config["dense_vector_name"]

    expected = models.VectorParams(
        size=embedding_config["dimensions"],
        distance=models.Distance(embedding_config["similarity"].capitalize()),
    )

    if not client.collection_exists(name):
        created = client.create_collection(
            collection_name=name,
            vectors_config={vector_name: expected},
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

    print(f"Vector name: {vector_name}")
    print(f"Dimensions: {actual.size}")
    print(f"Distance: {actual.distance.value}")
    print("Collection configuration: PASSED")
