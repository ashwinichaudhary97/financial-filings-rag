import hashlib
import json
import math
from pathlib import Path

from langchain_core.documents import Document
from langchain_qdrant import SparseVector


def validate_sparse_vector(vector: SparseVector) -> None:
    if len(vector.indices) != len(vector.values):
        raise ValueError("Sparse indices and values have different lengths.")

    if not vector.indices:
        raise ValueError("Sparse document vector is empty.")

    if len(set(vector.indices)) != len(vector.indices):
        raise ValueError("Sparse vector contains duplicate indices.")

    if any(index < 0 or index > 2**32 - 1 for index in vector.indices):
        raise ValueError("Sparse index exceeds uint32 bounds.")

    if any(not math.isfinite(value) or value <= 0 for value in vector.values):
        raise ValueError("Sparse vector contains invalid weights.")


def load_sparse_artifacts(
    artifact_dir: Path,
    documents: list[Document],
    sparse_config: dict,
    dense_manifest_path: Path,
    qdrant_config: dict,
) -> list[SparseVector]:
    manifest = json.loads((artifact_dir / "manifest.json").read_text(encoding="utf-8"))

    dense_manifest_bytes = dense_manifest_path.read_bytes()
    dense_manifest = json.loads(dense_manifest_bytes)

    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported sparse artifact schema.")

    if manifest["sparse_embedding_artifact_version"] != "v1":
        raise ValueError("Unsupported sparse artifact version.")

    if manifest["sparse_embedding_config"] != sparse_config:
        raise ValueError("Sparse embedding configuration mismatch.")

    if (
        sparse_config["config_version"]
        != qdrant_config["sparse_embedding_config_version"]
    ):
        raise ValueError("Sparse collection configuration mismatch.")

    if manifest["chunking_config_version"] != qdrant_config["chunking_config_version"]:
        raise ValueError("Sparse chunking configuration mismatch.")

    if manifest["source_documents_sha256"] != dense_manifest["source_documents_sha256"]:
        raise ValueError("Dense and sparse source documents differ.")

    if (
        manifest["dense_manifest_sha256"]
        != hashlib.sha256(dense_manifest_bytes).hexdigest()
    ):
        raise ValueError("Dense manifest checksum mismatch.")

    if manifest["document_count"] != len(documents):
        raise ValueError("Sparse manifest document count mismatch.")

    document_ids = [document.id for document in documents]

    if any(not document_id for document_id in document_ids):
        raise ValueError("Missing document identifier.")

    if len(set(document_ids)) != len(document_ids):
        raise ValueError("Duplicate document identifiers.")

    path = artifact_dir / "vectors.jsonl"
    raw = path.read_bytes()

    file_metadata = manifest["files"]["vectors.jsonl"]

    if len(raw) != file_metadata["size_bytes"]:
        raise ValueError("Sparse artifact size mismatch.")

    if hashlib.sha256(raw).hexdigest() != file_metadata["sha256"]:
        raise ValueError("Sparse artifact checksum mismatch.")

    records = [json.loads(line) for line in raw.decode("utf-8").splitlines()]

    if len(records) != len(documents):
        raise ValueError("Sparse artifact vector count mismatch.")

    vectors = []

    for document_id, record in zip(document_ids, records, strict=True):
        if record["document_id"] != document_id:
            raise ValueError("Sparse document identifier or order mismatch.")

        vector = SparseVector(
            indices=record["indices"],
            values=record["values"],
        )

        validate_sparse_vector(vector)
        vectors.append(vector)

    return vectors
