"""Evaluate cross-encoder reranking on saved retrieval candidates."""

import json
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from financial_filings_rag.documents import iter_documents
from financial_filings_rag.reranking import (
    create_reranker,
    load_reranking_config,
    rank_candidates,
    score_candidates,
)
from financial_filings_rag.retrieval_evaluation import (
    load_evaluation_inputs,
)
from financial_filings_rag.retrieval_metrics import (
    aggregate_results,
    score_ranked_results,
)

SOURCE_REPORT = Path(
    "reports/experiments/phase10_hybrid_retrieval_20261218T133958037253Z.json"
)
DATASET_PATH = Path("data/evaluation/versions/v3/golden_dataset.jsonl")
MAPPING_PATH = Path(
    "data/processed/evidence_mappings/experiments/baseline_400_dataset_v3.json"
)
CHUNK_DIR = Path("data/processed/chunks/v5")
CONFIG_PATH = Path("configs/reranking.json")

CUTOFFS = [1, 3, 5, 10, 20]

BASELINES = {
    "R01": "E02",
    "R02": "E04",
    "R03": "E06",
}


def file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def ordered_union(*sequences: list[str]) -> list[str]:
    return list(dict.fromkeys(item for sequence in sequences for item in sequence))


def first_complete_rank(mapping, ranked_ids):
    for k in range(1, len(ranked_ids) + 1):
        metrics = score_ranked_results(mapping, ranked_ids, [k])

        if metrics and metrics[str(k)]["complete_evidence"]:
            return k

    return None


def main() -> None:
    torch.set_num_threads(2)

    source_hash = file_hash(SOURCE_REPORT)
    dataset_hash = file_hash(DATASET_PATH)
    mapping_hash = file_hash(MAPPING_PATH)

    source = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))

    assert source["dataset_version"] == "v3"
    assert source["dataset_sha256"] == dataset_hash
    assert source["evidence_mapping_sha256"] == mapping_hash

    config = load_reranking_config(CONFIG_PATH)

    questions, mappings = load_evaluation_inputs(
        dataset_path=DATASET_PATH,
        chunk_dir=CHUNK_DIR,
        mapping_path=MAPPING_PATH,
    )

    documents = list(iter_documents(CHUNK_DIR))
    document_lookup = {document.id: document for document in documents}

    assert len(documents) == 2436
    assert len(document_lookup) == len(documents)
    assert len(questions) == 20

    baseline_rows = {
        experiment_id: {
            row["question_id"]: row
            for row in source["experiments"][experiment_id]["questions"]
        }
        for experiment_id in BASELINES.values()
    }

    prepared = []

    for question in questions:
        question_id = question.question_id
        query = question.question

        pools = {}

        for rerank_id, baseline_id in BASELINES.items():
            row = baseline_rows[baseline_id][question_id]

            assert row["question"] == query

            ids = [result["chunk_id"] for result in row["retrieved"]]

            assert len(ids) == 20
            assert len(set(ids)) == len(ids)
            assert all(chunk_id in document_lookup for chunk_id in ids)

            pools[rerank_id] = ids

        pools["R04"] = ordered_union(pools["R01"], pools["R02"])

        unique_ids = ordered_union(*pools.values())

        prepared.append(
            {
                "question_id": question_id,
                "query": query,
                "answerability": question.answerability,
                "pools": pools,
                "unique_ids": unique_ids,
            }
        )

    total_pairs = sum(len(row["unique_ids"]) for row in prepared)

    naive_pairs = sum(len(ids) for row in prepared for ids in row["pools"].values())

    print("\n========== BENCHMARK INPUTS ==========")
    print("Dataset version: v3")
    print("Dataset SHA256:", dataset_hash)
    print("Evidence mapping SHA256:", mapping_hash)
    print("Source report SHA256:", source_hash)
    print("Documents:", len(documents))
    print("Questions:", len(questions))
    print("Unique question-chunk pairs:", total_pairs)
    print("Pairs without score reuse:", naive_pairs)
    print(
        "Redundant inference avoided:",
        f"{1 - total_pairs / naive_pairs:.2%}",
    )

    print("\n========== MODEL INITIALIZATION ==========")

    started = perf_counter()
    model = create_reranker(config, device="cpu")
    initialization_seconds = perf_counter() - started

    assert model.max_seq_length == config["max_sequence_length"]

    print(
        "Initialization seconds:",
        round(initialization_seconds, 4),
    )

    print("\n========== PAIRED TOKEN LENGTH ANALYSIS ==========")

    token_lengths = []
    truncated_pairs = 0
    truncation_rows = []

    for row in prepared:
        query = row["query"]

        passages = [
            document_lookup[chunk_id].page_content for chunk_id in row["unique_ids"]
        ]

        encoded = model.tokenizer(
            [query] * len(passages),
            passages,
            add_special_tokens=True,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )

        lengths = [len(ids) for ids in encoded["input_ids"]]

        assert len(lengths) == len(passages)

        token_lengths.extend(lengths)

        for chunk_id, length in zip(row["unique_ids"], lengths, strict=True):
            if length > model.max_seq_length:
                truncated_pairs += 1

                truncation_rows.append(
                    {
                        "question_id": row["question_id"],
                        "chunk_id": chunk_id,
                        "paired_token_count": length,
                        "overflow_tokens": (length - model.max_seq_length),
                    }
                )

    token_summary = {
        "pair_count": len(token_lengths),
        "minimum": min(token_lengths),
        "maximum": max(token_lengths),
        "mean": mean(token_lengths),
        "median": median(token_lengths),
        "truncated_pair_count": truncated_pairs,
        "truncated_pair_rate": (truncated_pairs / total_pairs),
    }

    print(json.dumps(token_summary, indent=2))

    print("\n========== MODEL WARMUP ==========")

    warmup_documents = [
        document_lookup[chunk_id]
        for chunk_id in prepared[0]["unique_ids"][: config["batch_size"]]
    ]

    score_candidates(
        model,
        prepared[0]["query"],
        warmup_documents,
        config,
    )

    results = {experiment_id: [] for experiment_id in ("R01", "R02", "R03", "R04")}

    shared_scoring = []

    print("\n========== RERANKING QUESTIONS ==========")

    benchmark_started = perf_counter()

    for row in prepared:
        question_id = row["question_id"]
        query = row["query"]
        mapping = mappings[question_id]

        unique_documents = [document_lookup[chunk_id] for chunk_id in row["unique_ids"]]

        started = perf_counter()

        scores = score_candidates(
            model,
            query,
            unique_documents,
            config,
        )

        scoring_seconds = perf_counter() - started

        score_lookup = dict(
            zip(
                row["unique_ids"],
                scores,
                strict=True,
            )
        )

        shared_scoring.append(
            {
                "question_id": question_id,
                "candidate_count": len(scores),
                "scoring_seconds": scoring_seconds,
                "scores": score_lookup,
            }
        )

        for experiment_id, ids in row["pools"].items():
            candidates = [document_lookup[chunk_id] for chunk_id in ids]

            started = perf_counter()

            ranked = rank_candidates(
                candidates,
                [score_lookup[chunk_id] for chunk_id in ids],
            )

            ranking_seconds = perf_counter() - started

            ranked_ids = [document.id for document, _ in ranked]

            assert set(ranked_ids) == set(ids)
            assert len(ranked_ids) == len(ids)

            metrics = score_ranked_results(mapping, ranked_ids, CUTOFFS)

            candidate_rank = first_complete_rank(mapping, ids)
            reranked_rank = first_complete_rank(mapping, ranked_ids)

            assert (candidate_rank is None) == (reranked_rank is None)

            results[experiment_id].append(
                {
                    "question_id": question_id,
                    "question": query,
                    "answerability": row["answerability"],
                    "candidate_count": len(ids),
                    "candidate_ids": ids,
                    "candidate_first_complete_rank": (candidate_rank),
                    "first_complete_rank": reranked_rank,
                    "ranking_seconds": ranking_seconds,
                    "latency_seconds": ranking_seconds,
                    "retrieved": [
                        {
                            "rank": rank,
                            "chunk_id": document.id,
                            "score": score,
                            "ticker": document.metadata["ticker"],
                            "fiscal_year": document.metadata["fiscal_year"],
                            "pages": document.metadata["pages"],
                        }
                        for rank, (document, score) in enumerate(ranked, start=1)
                    ],
                    "metrics": metrics,
                }
            )

        print(
            f"{question_id} | "
            f"Unique pairs={len(scores)} | "
            f"Scoring={scoring_seconds:.3f}s",
            flush=True,
        )

    benchmark_seconds = perf_counter() - benchmark_started

    experiments = {}

    print("\n========== RETRIEVAL QUALITY ==========")

    for experiment_id, rows in results.items():
        summary = aggregate_results(rows, CUTOFFS)

        # Shared inference cannot be attributed to an
        # individual candidate pool's production latency.
        summary.pop("latency_seconds", None)

        answerable = [row for row in rows if row["metrics"]]

        coverage = sum(
            row["first_complete_rank"] is not None for row in answerable
        ) / len(answerable)

        experiments[experiment_id] = {
            "baseline_experiment": BASELINES.get(experiment_id),
            "summary": summary,
            "candidate_coverage": coverage,
            "mean_candidate_count": mean(row["candidate_count"] for row in rows),
            "questions": rows,
        }

        metrics = summary["metrics"]

        print(
            f"{experiment_id} | "
            f"R@1={metrics['1']['evidence_recall']:.2%} | "
            f"R@3={metrics['3']['evidence_recall']:.2%} | "
            f"R@5={metrics['5']['evidence_recall']:.2%} | "
            f"R@10={metrics['10']['evidence_recall']:.2%} | "
            f"R@20={metrics['20']['evidence_recall']:.2%} | "
            f"MRR@20={metrics['20']['mrr']:.4f} | "
            f"Coverage={coverage:.2%}"
        )

    print("\n========== BASELINE COMPARISON ==========")

    for rerank_id, baseline_id in BASELINES.items():
        before = source["experiments"][baseline_id]["summary"]["metrics"]

        after = experiments[rerank_id]["summary"]["metrics"]

        print(f"{baseline_id} -> {rerank_id}")

        for k in CUTOFFS:
            key = str(k)

            delta = after[key]["evidence_recall"] - before[key]["evidence_recall"]

            print(
                f"  Recall@{k}: "
                f"{before[key]['evidence_recall']:.2%}"
                f" -> {after[key]['evidence_recall']:.2%}"
                f" ({delta * 100:+.2f} pp)"
            )

        print(f"  MRR@20: {before['20']['mrr']:.4f} -> {after['20']['mrr']:.4f}")

    print("\n========== QUESTION-LEVEL RANKS ==========")

    print(
        f"{'Question':<10}"
        f"{'E02':>6}{'R01':>6}"
        f"{'E04':>6}{'R02':>6}"
        f"{'E06':>6}{'R03':>6}"
        f"{'R04':>6}"
    )

    for index, row in enumerate(prepared):
        if row["answerability"] != "answerable":
            continue

        ranks = []

        for experiment_id in BASELINES:
            result = results[experiment_id][index]

            ranks.extend(
                [
                    result["candidate_first_complete_rank"],
                    result["first_complete_rank"],
                ]
            )

        ranks.append(results["R04"][index]["first_complete_rank"])

        print(
            f"{row['question_id']:<10}"
            + "".join(f"{rank if rank is not None else '-':>6}" for rank in ranks)
        )

    scoring_times = [row["scoring_seconds"] for row in shared_scoring]

    total_scoring_seconds = sum(scoring_times)

    performance = {
        "initialization_seconds": initialization_seconds,
        "benchmark_seconds": benchmark_seconds,
        "unique_pair_count": total_pairs,
        "naive_pair_count": naive_pairs,
        "total_scoring_seconds": total_scoring_seconds,
        "pairs_per_second": (total_pairs / total_scoring_seconds),
        "shared_scoring_median_seconds": median(scoring_times),
        "shared_scoring_p95_seconds": float(np.percentile(scoring_times, 95)),
    }

    print("\n========== CPU PERFORMANCE ==========")
    print(json.dumps(performance, indent=2))

    assert file_hash(DATASET_PATH) == dataset_hash
    assert file_hash(MAPPING_PATH) == mapping_hash
    assert file_hash(SOURCE_REPORT) == source_hash

    now = datetime.now(UTC)

    report = {
        "schema_version": 1,
        "created_at": now.isoformat(),
        "dataset_version": "v3",
        "dataset_sha256": dataset_hash,
        "evidence_mapping_sha256": mapping_hash,
        "source_report": SOURCE_REPORT.as_posix(),
        "source_report_sha256": source_hash,
        "reranking_config": config,
        "reranking_config_sha256": file_hash(CONFIG_PATH),
        "implementation_sha256": {
            path.as_posix(): file_hash(path)
            for path in (
                Path("src/financial_filings_rag/reranking.py"),
                Path(__file__),
                Path("uv.lock"),
            )
        },
        "runtime": {
            "device": "cpu",
            "cpu_threads": torch.get_num_threads(),
            "packages": {
                name: version(name)
                for name in (
                    "sentence-transformers",
                    "transformers",
                    "torch",
                    "numpy",
                )
            },
        },
        "cutoffs": CUTOFFS,
        "token_summary": token_summary,
        "truncated_pairs": truncation_rows,
        "performance": performance,
        "shared_scoring": shared_scoring,
        "experiments": experiments,
    }

    output_path = Path("reports/experiments") / (
        "phase11_reranking_" + now.strftime("%Y%m%dT%H%M%S%fZ") + ".json"
    )

    with output_path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(
            report,
            output,
            indent=2,
            allow_nan=False,
        )
        output.write("\n")

    print("\n========== BENCHMARK COMPLETE ==========")
    print("Report:", output_path)
    print("Report SHA256:", file_hash(output_path))
    print("Cloud retrieval calls: 0")
    print("Golden dataset changes: 0")
    print("STEP 108: PASSED")


if __name__ == "__main__":
    main()
