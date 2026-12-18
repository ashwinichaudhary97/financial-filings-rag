import json
from unittest.mock import patch

from financial_filings_rag.sparse_embeddings import (
    create_sparse_embeddings,
    load_sparse_embedding_config,
)


def test_load_sparse_embedding_config(tmp_path):
    config = {
        "schema_version": 1,
        "config_version": "v1",
        "model_id": "Qdrant/bm25",
        "language": "english",
        "batch_size": 64,
        "threads": 2,
        "parallel": None,
        "requires_idf": True,
        "bm25": {
            "k": 1.2,
            "b": 0.75,
            "avg_len": 256.0,
            "token_max_length": 40,
            "disable_stemmer": False,
        },
    }

    path = tmp_path / "sparse_embedding.json"
    path.write_text(json.dumps(config), encoding="utf-8")

    assert load_sparse_embedding_config(path) == config


def test_create_sparse_embeddings_forwards_configuration():
    config = {
        "model_id": "Qdrant/bm25",
        "language": "english",
        "batch_size": 32,
        "threads": 1,
        "parallel": None,
        "bm25": {
            "k": 1.5,
            "b": 0.6,
            "avg_len": 200.0,
            "token_max_length": 40,
            "disable_stemmer": False,
        },
    }

    with patch(
        "financial_filings_rag.sparse_embeddings.FastEmbedSparse"
    ) as constructor:
        embeddings = create_sparse_embeddings(config)

    constructor.assert_called_once_with(
        model_name="Qdrant/bm25",
        batch_size=32,
        threads=1,
        parallel=None,
        language="english",
        providers=["CPUExecutionProvider"],
        k=1.5,
        b=0.6,
        avg_len=200.0,
        token_max_length=40,
        disable_stemmer=False,
    )

    assert embeddings is constructor.return_value
