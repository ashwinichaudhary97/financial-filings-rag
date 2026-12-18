"""Configuration-driven dense embedding model."""

import json
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings


def load_embedding_config(config_path: Path) -> dict:
    """Load the embedding configuration."""
    return json.loads(config_path.read_text(encoding="utf-8-sig"))


def create_embeddings(
    config: dict,
    device: str = "cpu",
) -> HuggingFaceEmbeddings:
    """Create the configured dense embedding model."""
    encode_kwargs = {
        "batch_size": config["batch_size"],
        "normalize_embeddings": config["normalize_embeddings"],
        "precision": config["precision"],
    }

    return HuggingFaceEmbeddings(
        model_name=config["model_id"],
        model_kwargs={
            "device": device,
            "revision": config["model_revision"],
            "trust_remote_code": False,
        },
        encode_kwargs={
            **encode_kwargs,
            "prompt": config["document_prompt"],
        },
        query_encode_kwargs={
            **encode_kwargs,
            "prompt": config["query_prompt"],
        },
        multi_process=False,
        show_progress=False,
    )
