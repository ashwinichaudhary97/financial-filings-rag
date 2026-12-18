"""Validated embedding artifacts and Qdrant point preparation."""

import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from qdrant_client import models

from financial_filings_rag.documents import iter_documents


def load_index_artifacts(
    artifact_dir: Path,
    chunk_dir: Path,
    embedding_config: dict,
    qdrant_config: dict,
) -> tuple[list[Document], np.ndarray]:
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))

    if manifest["embedding_config"] != embedding_config:
        raise ValueError("Embedding configuration mismatch")

    if manifest["chunking_config_version"] != qdrant_config["chunking_config_version"]:
        raise ValueError("Chunking configuration mismatch")

    for filename in ("vectors.npy", "document_ids.json"):
        actual_hash = sha256((artifact_dir / filename).read_bytes()).hexdigest()

        if actual_hash != manifest["files"][filename]["sha256"]:
            raise ValueError(f"Artifact checksum mismatch: {filename}")

    documents = list(iter_documents(chunk_dir))

    saved_ids = json.loads(
        (artifact_dir / "document_ids.json").read_text(encoding="utf-8")
    )

    if saved_ids != [doc.id for doc in documents]:
        raise ValueError("Document identifier alignment mismatch")

    if len(saved_ids) != len(set(saved_ids)):
        raise ValueError("Duplicate document identifiers")

    if any(
        doc.metadata["chunking_config_version"]
        != qdrant_config["chunking_config_version"]
        for doc in documents
    ):
        raise ValueError("Document chunking configuration mismatch")

    vectors = np.load(
        artifact_dir / "vectors.npy",
        allow_pickle=False,
    )

    dimensions = embedding_config["dimensions"]

    if manifest["document_count"] != len(documents):
        raise ValueError("Manifest document count mismatch")

    if manifest["dimensions"] != dimensions:
        raise ValueError("Manifest dimension mismatch")

    if vectors.shape != (len(documents), dimensions):
        raise ValueError("Invalid vector matrix shape")

    if str(vectors.dtype) != embedding_config["precision"]:
        raise ValueError("Invalid vector precision")

    if str(vectors.dtype) != manifest["dtype"]:
        raise ValueError("Manifest vector precision mismatch")

    if not np.isfinite(vectors).all():
        raise ValueError("Non-finite vector values")

    if embedding_config["normalize_embeddings"]:
        norms = np.linalg.norm(vectors, axis=1)

        if not np.allclose(norms, 1.0, atol=1e-5, rtol=0):
            raise ValueError("Invalid vector normalization")

    return documents, vectors


def iter_points(
    documents: list[Document],
    vectors: np.ndarray,
    config: dict,
) -> Iterator[models.PointStruct]:
    for document, vector in zip(documents, vectors, strict=True):
        yield models.PointStruct(
            id=document.id,
            vector={
                config["dense_vector_name"]: vector.tolist(),
            },
            payload={
                config["content_payload_key"]: document.page_content,
                config["metadata_payload_key"]: document.metadata,
            },
        )


def index_documents(
    client,
    documents: list[Document],
    vectors: np.ndarray,
    config: dict,
    batch_size: int = 64,
) -> int:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    if len(documents) != len(vectors):
        raise ValueError("Document and vector count mismatch")

    name = config["collection_name"]
    uploaded = 0

    for start in range(0, len(documents), batch_size):
        end = start + batch_size

        points = list(
            iter_points(
                documents[start:end],
                vectors[start:end],
                config,
            )
        )

        result = client.upsert(
            collection_name=name,
            points=points,
            wait=True,
        )

        if result.status != models.UpdateStatus.COMPLETED:
            raise RuntimeError(f"Batch upload failed at document {start}")

        uploaded += len(points)
        print(f"Indexed {uploaded}/{len(documents)} documents")

    return uploaded
