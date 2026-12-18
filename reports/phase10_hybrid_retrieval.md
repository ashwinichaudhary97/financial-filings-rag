# Hybrid Retrieval Evaluation

Implemented BGE dense retrieval, FastEmbed BM25 sparse retrieval,
and Qdrant-native reciprocal rank fusion with metadata filtering.
Indexed and verified 2,436 chunks from 12 SEC 10-K filings.

## Results

Evaluated golden dataset v3: 20 development questions,
including 19 answerable questions. Evidence Recall and Complete
Evidence coincide for the current single-group questions.

| Configuration | R@1 | R@3 | R@5 | R@10 | R@20 | MRR@20 | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense | 5.26% | 21.05% | 36.84% | 63.16% | 73.68% | 0.2661 | 269.43 | 738.50 |
| Dense filtered | 5.26% | 31.58% | 47.37% | 68.42% | 78.95% | 0.3210 | 267.33 | 492.58 |
| Sparse | 21.05% | 36.84% | 36.84% | 57.89% | 63.16% | 0.3086 | 192.33 | 243.52 |
| Sparse filtered | 26.32% | 47.37% | 57.89% | 73.68% | 73.68% | 0.3944 | 194.19 | 641.34 |
| Hybrid | 15.79% | 26.32% | 47.37% | 57.89% | 73.68% | 0.3365 | 288.59 | 691.15 |
| Hybrid filtered | 15.79% | 26.32% | 63.16% | 78.95% | 78.95% | 0.4045 | 275.76 | 1132.01 |

## Findings

- Filtered hybrid retrieval improved Recall@5 by 33.33% relative
  to filtered dense retrieval, with 3.15% higher median latency.
- Microsoft Recall@5 improved from 0% to 60%.
- Filtered sparse retrieval achieved the highest Recall@1 and Recall@3.
- The filtered dense-sparse top-20 union covered 84.21% of answerable
  questions, compared with 78.95% for filtered hybrid retrieval.
- Q005, Q013, and Q018 remained uncovered across all saved candidate pools.
- Generated 2,436 sparse vectors with 249,872 nonzero entries in
  approximately 1.03 seconds, excluding initialization and persistence.

## Limitations

Evaluation used a small development dataset. Tail latency estimates
are sensitive to network variability and sample size. Candidate union
coverage does not represent the internal RRF prefetch pool.
Golden annotations remained unchanged. Reranking was not evaluated.

## Reproducibility

- [Benchmark results](experiments/phase10_hybrid_retrieval_20261218T133958037253Z.json)
- [Comparative analysis](experiments/phase10_hybrid_retrieval_20261218T133958037253Z_analysis.json)
- [Sparse generation](../scripts/generate_sparse_embeddings.py)
- [Benchmark script](../scripts/benchmark_hybrid_retrieval.py)

Retained scripts passed static and import validation but were not
independently executed end to end. Original reports contain the
authoritative measurements.
