"""Validated embedding artifacts and Qdrant point preparation."""

import json
from collections.abc import Iterator
from hashlib import sha256
from pathlib import Path

import numpy as np
from langchain_core.documents import Document
from langchain_qdrant import SparseVector
from qdrant_client import models

from financial_filings_rag.documents import iter_documents
from financial_filings_rag.sparse_artifacts import validate_sparse_vector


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


def validate_index_inputs(
    documents: list[Document],
    vectors: np.ndarray,
    config: dict,
    sparse_vectors: list[SparseVector] | None = None,
) -> None:
    if len(documents) != len(vectors):
        raise ValueError("Document and vector count mismatch")

    sparse_name = config.get("sparse_vector_name")

    if sparse_name is None:
        if sparse_vectors is not None:
            raise ValueError("Sparse vectors supplied for dense-only indexing")
        return

    if not sparse_name or sparse_name == config["dense_vector_name"]:
        raise ValueError("Invalid sparse vector name")

    if sparse_vectors is None:
        raise ValueError("Sparse vectors are required for hybrid indexing")

    if len(documents) != len(sparse_vectors):
        raise ValueError("Document and sparse vector count mismatch")

    for vector in sparse_vectors:
        validate_sparse_vector(vector)


def iter_points(
    documents: list[Document],
    vectors: np.ndarray,
    config: dict,
    *,
    sparse_vectors: list[SparseVector] | None = None,
) -> Iterator[models.PointStruct]:
    validate_index_inputs(documents, vectors, config, sparse_vectors)

    for index, (document, vector) in enumerate(zip(documents, vectors, strict=True)):
        point_vectors = {
            config["dense_vector_name"]: vector.tolist(),
        }

        if sparse_vectors is not None:
            sparse = sparse_vectors[index]

            point_vectors[config["sparse_vector_name"]] = models.SparseVector(
                indices=sparse.indices,
                values=sparse.values,
            )

        yield models.PointStruct(
            id=document.id,
            vector=point_vectors,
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
    *,
    sparse_vectors: list[SparseVector] | None = None,
) -> int:
    if batch_size <= 0:
        raise ValueError("Batch size must be positive")

    validate_index_inputs(documents, vectors, config, sparse_vectors)

    name = config["collection_name"]
    uploaded = 0

    for start in range(0, len(documents), batch_size):
        end = start + batch_size

        sparse_batch = sparse_vectors[start:end] if sparse_vectors is not None else None

        points = list(
            iter_points(
                documents[start:end],
                vectors[start:end],
                config,
                sparse_vectors=sparse_batch,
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
