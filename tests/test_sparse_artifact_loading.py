import hashlib
import json

import pytest
from langchain_core.documents import Document

from financial_filings_rag.sparse_artifacts import load_sparse_artifacts


def sha256(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def artifacts(tmp_path):
    documents = [
        Document(id="doc-1", page_content="Revenue"),
        Document(id="doc-2", page_content="Operating income"),
    ]

    sparse_config = {"config_version": "v1"}

    qdrant_config = {
        "chunking_config_version": "v2",
        "sparse_embedding_config_version": "v1",
    }

    dense_manifest_path = tmp_path / "dense_manifest.json"

    dense_manifest_path.write_text(
        json.dumps({"source_documents_sha256": "source-hash"}),
        encoding="utf-8",
    )

    records = [
        {
            "document_id": document.id,
            "indices": [100, 200],
            "values": [1.0, 2.0],
        }
        for document in documents
    ]

    manifest = {
        "schema_version": 1,
        "sparse_embedding_artifact_version": "v1",
        "sparse_embedding_config": sparse_config.copy(),
        "chunking_config_version": "v2",
        "document_count": len(documents),
        "source_documents_sha256": "source-hash",
        "dense_manifest_sha256": sha256(dense_manifest_path.read_bytes()),
    }

    return (
        {
            "artifact_dir": tmp_path,
            "documents": documents,
            "sparse_config": sparse_config,
            "dense_manifest_path": dense_manifest_path,
            "qdrant_config": qdrant_config,
        },
        records,
        manifest,
    )


def write_artifacts(arguments, records, manifest):
    directory = arguments["artifact_dir"]

    raw = "".join(json.dumps(record) + "\n" for record in records).encode("utf-8")

    (directory / "vectors.jsonl").write_bytes(raw)

    manifest["files"] = {
        "vectors.jsonl": {
            "sha256": sha256(raw),
            "size_bytes": len(raw),
        }
    }

    (directory / "manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )


def test_load_valid_sparse_artifacts(artifacts):
    arguments, records, manifest = artifacts

    write_artifacts(arguments, records, manifest)

    vectors = load_sparse_artifacts(**arguments)

    assert len(vectors) == 2
    assert vectors[0].indices == [100, 200]
    assert vectors[0].values == [1.0, 2.0]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 2, "schema"),
        ("sparse_embedding_artifact_version", "v2", "version"),
        ("sparse_embedding_config", {}, "configuration"),
        ("chunking_config_version", "v3", "chunking"),
        ("document_count", 3, "document count"),
        ("source_documents_sha256", "different", "source documents"),
        ("dense_manifest_sha256", "different", "checksum"),
    ],
)
def test_reject_incompatible_manifest(
    artifacts,
    field,
    value,
    message,
):
    arguments, records, manifest = artifacts

    manifest[field] = value

    write_artifacts(arguments, records, manifest)

    with pytest.raises(ValueError, match=message):
        load_sparse_artifacts(**arguments)


def test_reject_reordered_sparse_records(artifacts):
    arguments, records, manifest = artifacts

    records.reverse()

    write_artifacts(arguments, records, manifest)

    with pytest.raises(ValueError, match="identifier or order"):
        load_sparse_artifacts(**arguments)


def test_reject_missing_sparse_record(artifacts):
    arguments, records, manifest = artifacts

    write_artifacts(arguments, records[:-1], manifest)

    with pytest.raises(ValueError, match="vector count"):
        load_sparse_artifacts(**arguments)


def test_reject_invalid_sparse_weights(artifacts):
    arguments, records, manifest = artifacts

    records[0]["values"][0] = -1.0

    write_artifacts(arguments, records, manifest)

    with pytest.raises(ValueError, match="invalid weights"):
        load_sparse_artifacts(**arguments)


def test_reject_corrupted_sparse_checksum(artifacts):
    arguments, records, manifest = artifacts

    write_artifacts(arguments, records, manifest)

    path = arguments["artifact_dir"] / "vectors.jsonl"

    raw = path.read_bytes().replace(b"1.0", b"9.0", 1)

    path.write_bytes(raw)

    with pytest.raises(ValueError, match="checksum"):
        load_sparse_artifacts(**arguments)


def test_reject_corrupted_sparse_size(artifacts):
    arguments, records, manifest = artifacts

    write_artifacts(arguments, records, manifest)

    path = arguments["artifact_dir"] / "vectors.jsonl"

    path.write_bytes(path.read_bytes() + b"\n")

    with pytest.raises(ValueError, match="size mismatch"):
        load_sparse_artifacts(**arguments)
