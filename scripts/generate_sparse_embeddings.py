"""Generate sparse embeddings for the baseline financial corpus."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from platform import platform, python_version
from statistics import mean, median
from time import perf_counter

from financial_filings_rag.embeddings import load_embedding_config
from financial_filings_rag.indexing import load_index_artifacts
from financial_filings_rag.sparse_artifacts import validate_sparse_vector
from financial_filings_rag.sparse_embeddings import (
    create_sparse_embeddings,
    get_sparse_model_resources,
    load_sparse_embedding_config,
)
from financial_filings_rag.vector_store import load_qdrant_config


def main() -> None:
    profile = "baseline_400"
    chunk_dir = Path("data/processed/chunks/v5")
    dense_dir = Path("data/embeddings/experiments") / profile
    output_dir = Path("data/embeddings/sparse/v1") / profile
    source_path = (
        Path("data/embeddings/input/experiments") / f"documents_{profile}.jsonl"
    )

    if output_dir.exists():
        raise FileExistsError(output_dir)

    embedding_config = load_embedding_config(Path("configs/embedding.json"))
    sparse_config = load_sparse_embedding_config(Path("configs/sparse_embedding.json"))
    qdrant_config = load_qdrant_config(
        Path("configs/experiments/qdrant_hybrid_v1.json")
    )

    documents, dense_vectors = load_index_artifacts(
        dense_dir, chunk_dir, embedding_config, qdrant_config
    )
    del dense_vectors

    dense_manifest_path = dense_dir / "manifest.json"
    dense_manifest_bytes = dense_manifest_path.read_bytes()
    dense_manifest = json.loads(dense_manifest_bytes)

    source_bytes = source_path.read_bytes()
    source_hash = sha256(source_bytes).hexdigest()

    if source_hash != dense_manifest["source_documents_sha256"]:
        raise ValueError("Dense source document hash mismatch.")

    source_records = [json.loads(line) for line in source_bytes.splitlines()]

    for document, record in zip(documents, source_records, strict=True):
        if (
            document.id != record["document_id"]
            or document.page_content != record["page_content"]
            or document.metadata != record["metadata"]
        ):
            raise ValueError("Source document mismatch.")

    del source_records, source_bytes

    started = perf_counter()
    embeddings = create_sparse_embeddings(sparse_config)
    initialization_seconds = perf_counter() - started

    resources = get_sparse_model_resources(embeddings)
    texts = [document.page_content for document in documents]

    embeddings.embed_documents(texts[: sparse_config["batch_size"]])

    started = perf_counter()
    vectors = embeddings.embed_documents(texts)
    embedding_seconds = perf_counter() - started

    if len(vectors) != len(documents):
        raise ValueError("Sparse vector count mismatch.")

    for vector in vectors:
        validate_sparse_vector(vector)

    sizes = [len(vector.indices) for vector in vectors]

    output_dir.mkdir(parents=True, exist_ok=False)
    vectors_path = output_dir / "vectors.jsonl"

    with vectors_path.open("x", encoding="utf-8", newline="\n") as output:
        for document, vector in zip(documents, vectors, strict=True):
            pairs = sorted(zip(vector.indices, vector.values, strict=True))
            record = {
                "document_id": document.id,
                "indices": [index for index, _ in pairs],
                "values": [value for _, value in pairs],
            }
            output.write(
                json.dumps(
                    record,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )

    manifest = {
        "schema_version": 1,
        "sparse_embedding_artifact_version": "v1",
        "profile": profile,
        "created_at": datetime.now(UTC).isoformat(),
        "sparse_embedding_config": sparse_config,
        "chunking_config_version": qdrant_config["chunking_config_version"],
        "document_count": len(documents),
        "source_documents_sha256": source_hash,
        "dense_manifest_sha256": sha256(dense_manifest_bytes).hexdigest(),
        "model_resources": resources,
        "files": {
            "vectors.jsonl": {
                "sha256": sha256(vectors_path.read_bytes()).hexdigest(),
                "size_bytes": vectors_path.stat().st_size,
            }
        },
        "runtime": {
            "python": python_version(),
            "platform": platform(),
            "device": "cpu",
            "packages": {
                name: version(name)
                for name in (
                    "fastembed",
                    "langchain-qdrant",
                    "numpy",
                    "mmh3",
                    "py-rust-stemmers",
                )
            },
        },
        "validation": {
            "total_nonzero": sum(sizes),
            "unique_indices": len(
                {index for vector in vectors for index in vector.indices}
            ),
            "minimum_nonzero": min(sizes),
            "maximum_nonzero": max(sizes),
            "mean_nonzero": mean(sizes),
            "median_nonzero": median(sizes),
            "invalid_vectors": 0,
            "empty_vectors": 0,
        },
        "performance": {
            "initialization_seconds": initialization_seconds,
            "embedding_seconds": embedding_seconds,
            "documents_per_second": (len(documents) / embedding_seconds),
        },
    }

    with (output_dir / "manifest.json").open(
        "x", encoding="utf-8", newline="\n"
    ) as output:
        json.dump(manifest, output, indent=2, allow_nan=False)
        output.write("\n")

    print("Sparse artifacts:", output_dir)
    print("Documents:", len(documents))
    print("Nonzero entries:", sum(sizes))
    print("Embedding seconds:", embedding_seconds)


if __name__ == "__main__":
    main()
