# Cross-Encoder Reranking Evaluation

Evaluated cross-encoder/ms-marco-MiniLM-L6-v2 on saved
retrieval candidates using unchanged golden dataset v3.

## Results

| Strategy | R@1 | R@3 | R@5 | R@10 | R@20 | MRR@20 |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 5.26% | 31.58% | 47.37% | 68.42% | 78.95% | 0.3210 |
| Dense + rerank | 15.79% | 47.37% | 52.63% | 78.95% | 78.95% | 0.3724 |
| Sparse | 26.32% | 47.37% | 57.89% | 73.68% | 73.68% | 0.3944 |
| Sparse + rerank | 15.79% | 47.37% | 57.89% | 73.68% | 73.68% | 0.3777 |
| Hybrid | 15.79% | 26.32% | 63.16% | 78.95% | 78.95% | 0.4045 |
| Hybrid + rerank | 15.79% | 47.37% | 63.16% | 78.95% | 78.95% | 0.3751 |
| Union + rerank | 15.79% | 47.37% | 57.89% | 84.21% | 84.21% | 0.3691 |

All configurations used metadata filtering.

## Findings

- Dense reranking improved MRR by approximately 16%.
- Hybrid reranking improved Recall@3 by 21.05 percentage points
  but reduced MRR and did not improve Recall@5.
- Dense-sparse union reranking achieved the highest Recall@10.
- Shared scoring evaluated 628 unique pairs in 95.65 seconds
  at 6.57 pairs per second, avoiding 65.59% redundant inference.
- 14 of 628 pairs exceeded the 512-token sequence limit.
- Q005, Q013 and Q018 remained uncovered.

## Decision and limitations

Retained filtered hybrid retrieval as the provisional default
and cross-encoder reranking as an optional component.

Results are based on 19 answerable development questions.
Shared inference timing does not represent individual pipeline
latency. Evidence loss from truncation was not established.
Final retrieval selection remains subject to end-to-end RAG evaluation.

## Artifacts

- [Benchmark results](experiments/phase11_reranking_20261218T140550843104Z.json)
- [Benchmark script](../scripts/benchmark_reranking.py)
- [Model configuration](../configs/reranking.json)
