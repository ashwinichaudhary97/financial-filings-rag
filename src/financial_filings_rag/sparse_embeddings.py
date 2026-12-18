import hashlib
import json
from pathlib import Path

from langchain_qdrant import FastEmbedSparse


def load_sparse_embedding_config(path: Path) -> dict:
    with path.open(encoding="utf-8-sig") as file:
        return json.load(file)


def create_sparse_embeddings(config: dict) -> FastEmbedSparse:
    return FastEmbedSparse(
        model_name=config["model_id"],
        batch_size=config["batch_size"],
        threads=config["threads"],
        parallel=config["parallel"],
        language=config["language"],
        providers=["CPUExecutionProvider"],
        **config["bm25"],
    )


def get_sparse_model_resources(embeddings: FastEmbedSparse) -> dict:
    backend = embeddings._model.model
    model_dir = Path(backend._model_dir)

    filenames = ("config.json", f"{backend.language}.txt")

    return {
        "snapshot": model_dir.name,
        "files": {
            filename: hashlib.sha256((model_dir / filename).read_bytes()).hexdigest()
            for filename in filenames
        },
    }


def validate_sparse_model_resources(
    embeddings: FastEmbedSparse,
    expected: dict,
) -> None:
    actual = get_sparse_model_resources(embeddings)

    if actual["files"] != expected["files"]:
        raise ValueError("Sparse model resource checksum mismatch")
