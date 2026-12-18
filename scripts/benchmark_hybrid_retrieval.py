"""Repeat the six-experiment hybrid retrieval benchmark."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from subprocess import check_output
from time import perf_counter

import torch
from langchain_qdrant import RetrievalMode

from financial_filings_rag.embeddings import (
    create_embeddings,
    load_embedding_config,
)
from financial_filings_rag.indexing import load_index_artifacts
from financial_filings_rag.retrieval import (
    build_metadata_filter,
    load_retrieval_config,
    retrieve_with_score,
)
from financial_filings_rag.retrieval_evaluation import (
    get_experiment_definitions,
    load_evaluation_inputs,
    run_hybrid_experiments,
)
from financial_filings_rag.sparse_artifacts import (
    load_sparse_artifacts,
)
from financial_filings_rag.sparse_embeddings import (
    create_sparse_embeddings,
    load_sparse_embedding_config,
    validate_sparse_model_resources,
)
from financial_filings_rag.vector_store import (
    create_qdrant_client,
    load_qdrant_config,
)


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def main() -> None:
    torch.set_num_threads(2)

    dataset_path = Path("data/evaluation/versions/v3/golden_dataset.jsonl")
    mapping_path = Path(
        "data/processed/evidence_mappings/experiments/baseline_400_dataset_v3.json"
    )
    chunk_dir = Path("data/processed/chunks/v5")
    dense_dir = Path("data/embeddings/experiments/baseline_400")
    sparse_dir = Path("data/embeddings/sparse/v1/baseline_400")

    historical_path = Path(
        "reports/experiments/phase10_hybrid_retrieval_20261218T133958037253Z.json"
    )
    historical = json.loads(historical_path.read_text(encoding="utf-8"))

    embedding_config = load_embedding_config(Path("configs/embedding.json"))
    sparse_config = load_sparse_embedding_config(Path("configs/sparse_embedding.json"))
    qdrant_config = load_qdrant_config(
        Path("configs/experiments/qdrant_hybrid_v1.json")
    )
    retrieval_config = load_retrieval_config(
        Path("configs/experiments/retrieval_hybrid_v1.json")
    )

    for key, config in (
        ("embedding_config", embedding_config),
        ("sparse_embedding_config", sparse_config),
        ("qdrant_config", qdrant_config),
        ("retrieval_config", retrieval_config),
    ):
        if historical[key] != config:
            raise ValueError(f"Benchmark configuration changed: {key}")

    documents, vectors = load_index_artifacts(
        dense_dir, chunk_dir, embedding_config, qdrant_config
    )
    del vectors

    sparse_vectors = load_sparse_artifacts(
        sparse_dir,
        documents,
        sparse_config,
        dense_dir / "manifest.json",
        qdrant_config,
    )
    del sparse_vectors

    questions, mappings = load_evaluation_inputs(
        dataset_path=dataset_path,
        chunk_dir=chunk_dir,
        mapping_path=mapping_path,
    )

    dataset_hash = file_hash(dataset_path)
    mapping_hash = file_hash(mapping_path)

    if (
        dataset_hash != historical["dataset_sha256"]
        or mapping_hash != historical["evidence_mapping_sha256"]
    ):
        raise ValueError("Historical evaluation inputs changed.")

    dense_embeddings = create_embeddings(embedding_config, device="cpu")
    sparse_embeddings = create_sparse_embeddings(sparse_config)

    sparse_manifest = json.loads(
        (sparse_dir / "manifest.json").read_text(encoding="utf-8")
    )

    validate_sparse_model_resources(
        sparse_embeddings, sparse_manifest["model_resources"]
    )

    client = create_qdrant_client()
    collection_name = qdrant_config["collection_name"]

    before = client.get_collection(collection_name)

    if before.status.value != "green" or before.points_count != len(documents):
        raise RuntimeError("Hybrid collection is not ready.")

    warmup_filter = build_metadata_filter(
        qdrant_config,
        ticker="MSFT",
        fiscal_years=[2024, 2025],
    )

    for mode in (
        RetrievalMode.DENSE,
        RetrievalMode.SPARSE,
        RetrievalMode.HYBRID,
    ):
        for metadata_filter in (None, warmup_filter):
            retrieve_with_score(
                client,
                "Financial statements and operating results",
                mode,
                qdrant_config,
                retrieval_config,
                dense_embeddings=dense_embeddings,
                sparse_embeddings=sparse_embeddings,
                metadata_filter=metadata_filter,
            )

    started = perf_counter()

    experiments = run_hybrid_experiments(
        client,
        dense_embeddings,
        sparse_embeddings,
        documents,
        questions,
        mappings,
        qdrant_config,
        retrieval_config,
    )

    benchmark_seconds = perf_counter() - started

    after = client.get_collection(collection_name)

    if (
        after.status.value != "green"
        or after.points_count != before.points_count
        or file_hash(dataset_path) != dataset_hash
        or file_hash(mapping_path) != mapping_hash
    ):
        raise RuntimeError("Benchmark inputs or collection changed.")

    now = datetime.now(UTC)

    report = {
        "schema_version": 1,
        "created_at": now.isoformat(),
        "base_git_commit": check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "working_tree_status": check_output(
            ["git", "status", "--short"], text=True
        ).splitlines(),
        "implementation_sha256": {
            path.as_posix(): file_hash(path)
            for path in sorted(Path("src").rglob("*.py"))
        },
        "dataset_version": "v3",
        "dataset_sha256": dataset_hash,
        "evidence_mapping_sha256": mapping_hash,
        "historical_report_sha256": file_hash(historical_path),
        "profile": "baseline_400",
        "document_count": len(documents),
        "dense_manifest_sha256": file_hash(dense_dir / "manifest.json"),
        "sparse_manifest_sha256": file_hash(sparse_dir / "manifest.json"),
        "embedding_config": embedding_config,
        "sparse_embedding_config": sparse_config,
        "sparse_model_resources": sparse_manifest["model_resources"],
        "qdrant_config": qdrant_config,
        "retrieval_config": retrieval_config,
        "collection_state": after.model_dump(mode="json"),
        "cutoffs": retrieval_config["evaluation_cutoffs"],
        "cpu_threads": 2,
        "device": "cpu",
        "experiment_definitions": get_experiment_definitions(),
        "warmup_calls": 6,
        "measured_retrieval_calls": sum(
            len(experiment["questions"]) for experiment in experiments.values()
        ),
        "benchmark_seconds": benchmark_seconds,
        "experiments": experiments,
    }

    output_path = Path("reports/experiments") / (
        "phase10_hybrid_repeat_" + now.strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    )

    with output_path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")

    for experiment_id, experiment in experiments.items():
        metrics = experiment["summary"]["metrics"]

        print(
            f"{experiment_id} | "
            f"Recall@5={metrics['5']['evidence_recall']:.2%} | "
            f"Recall@10={metrics['10']['evidence_recall']:.2%} | "
            f"Recall@20={metrics['20']['evidence_recall']:.2%} | "
            f"MRR={metrics['20']['mrr']:.4f}"
        )

    print("Report:", output_path)


if __name__ == "__main__":
    main()
