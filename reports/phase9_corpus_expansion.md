# Phase 9 - Corpus Expansion and Chunking Profile Evaluation

## Objective

Expanded the financial retrieval corpus from one company to three
companies and evaluated practical chunking configurations using
controlled dense retrieval experiments.

## Corpus and Evaluation Dataset

- Companies: Apple, Microsoft, and Walmart.
- Reporting periods: FY2022-FY2025.
- Annual filings: 12.
- Golden dataset: v3.
- Development questions: 20.
- Answerable questions: 19.
- Unanswerable questions: 1.
- Evidence anchors: 42.

The original ten golden questions were preserved without modification.
Nullable canonical element offsets were supported, recoverable element
alignments were restored during chunk preparation, and oversized chunks
were split using exact tokenizer-based budget enforcement.

## Chunking Profiles

| Profile | Target tokens | Overlap | Table limit | Chunks | Evidence availability |
|---|---:|---:|---:|---:|---:|
| Small | 128 | 16 | 160 | 8045 | 94.74% |
| Medium | 256 | 32 | 300 | 3866 | 100% |
| Baseline | 400 | 50 | 460 | 2436 | 100% |

Evidence availability measures whether complete annotated evidence can
be mapped to the generated chunks, independently of retrieval ranking.

## Embedding and Indexing Validation

Generated 14,347 normalized float32 embeddings using the pinned
BAAI/bge-small-en-v1.5 model revision on a Kaggle T4 GPU.

All embeddings satisfied dimensionality, finite-value, normalization,
and model input-length requirements.

Indexed each profile into a separate Qdrant Cloud collection using
384-dimensional cosine similarity vectors.

Full collection verification confirmed exact point counts, matching
document identifiers, identical payloads, and zero vector differences.
Existing collection point counts remained unchanged.

| Profile | Embedding time (s) | Upload time (s) |
|---|---:|---:|
| Small | 30.622 | 112.519 |
| Medium | 25.620 | 93.198 |
| Baseline | 24.710 | 76.121 |

All experimental collections reported green status.

## Cloud Resource Consumption

| Resource | Before | After |
|---|---:|---:|
| Disk (MiB) | 338.36 | 415.27 |
| RAM (MiB) | 330.96 | 380.69 |
| CPU (vCPU) | 0.04 | 0.05 |
| Total points | 56956 | 71303 |

Observed resource consumption remained within the free-tier capacity.

## Retrieval Methodology

Evaluated two dense retrieval configurations per chunking profile:

- E01: Unfiltered dense retrieval.
- E02: Metadata-filtered dense retrieval.

Executed 120 measured retrieval calls and three warm-up calls using
the same embedding model, dataset, cloud cluster, and retrieval cutoffs.

Metadata filters were derived from query text rather than golden
evidence annotations.

Retrieval effectiveness metrics were aggregated over answerable
questions. Latency measurements included all development questions.

## Fixed-Depth Retrieval Results

| Profile | Experiment | CE@5 | CE@10 | CE@20 | MRR@20 |
|---|---|---:|---:|---:|---:|
| Small | E01 | 15.79% | 31.58% | 47.37% | 0.2871 |
| Small | E02 | 15.79% | 36.84% | 57.89% | 0.3386 |
| Medium | E01 | 26.32% | 47.37% | 57.89% | 0.1997 |
| Medium | E02 | 31.58% | 57.89% | 68.42% | 0.2842 |
| Baseline | E01 | 36.84% | 63.16% | 73.68% | 0.2661 |
| Baseline | E02 | 47.37% | 68.42% | 78.95% | 0.3210 |

CE denotes complete evidence rate. MRR measures the reciprocal rank
of the first relevant retrieved chunk.

Metadata filtering improved complete evidence retrieval at top 20
across all three profiles.

## Equal Token-Budget Results

Metadata-filtered complete evidence rates:

| Token budget | Small | Medium | Baseline |
|---|---:|---:|---:|
| 1024 | 21.05% | 21.05% | 15.79% |
| 2048 | 47.37% | 52.63% | 42.11% |
| 4096 | 57.89% | 68.42% | 68.42% |

Token budgets were evaluated offline using contiguous ranked prefixes
and recorded embedding token counts.

## Original Benchmark Regression

The baseline profile preserved the original Apple benchmark results
after corpus expansion.

| Metric | Phase 8 E02 | Phase 9 E02 |
|---|---:|---:|
| CE@5 | 66.67% | 66.67% |
| CE@10 | 88.89% | 88.89% |
| CE@20 | 88.89% | 88.89% |
| MRR@20 | 0.5275 | 0.5275 |

First complete evidence ranks also remained unchanged for the original
nine answerable questions.

## Company-Level Results

Baseline metadata-filtered retrieval:

| Company | Answerable | CE@5 | CE@10 | CE@20 |
|---|---:|---:|---:|---:|
| Apple | 9 | 66.67% | 88.89% | 88.89% |
| Microsoft | 5 | 0.00% | 20.00% | 60.00% |
| Walmart | 5 | 60.00% | 80.00% | 80.00% |

The newly introduced questions produced lower retrieval effectiveness,
with Microsoft representing the weakest evaluated subset.

## Persistent Retrieval Failures

Four questions lacked complete evidence within the top 20 results
across all six configurations:

| Question | Required information |
|---|---|
| Q005 | Apple FY2022-FY2023 net income comparison |
| Q012 | Microsoft FY2023 reportable business segments |
| Q013 | Microsoft FY2023-FY2024 operating income comparison |
| Q018 | Walmart FY2023-FY2024 operating income comparison |

Offline inspection confirmed that the required annotated evidence
existed in the baseline chunks.

Observed failure patterns included financial metric ambiguity,
incorrect comparison periods, consolidated versus segment-level
ambiguity, and weak financial statement ranking.

Permissive fiscal-year filtering admitted later filings that sometimes
competed with evidence from the requested reporting period.

## Development Decision

Selected the 400-token profile as the provisional development baseline
because it achieved the highest fixed-depth complete evidence rates,
full mapped evidence availability, and the lowest vector count.

Retained the 256-token profile as an optimization candidate because
it achieved the strongest measured complete evidence rate under the
2048-token budget.

Retained the 128-token profile as an experimental reference.

Hybrid retrieval, reranking, and temporal filtering experiments were
identified as subsequent optimization directions.

## Limitations

- The benchmark contains 19 answerable development questions and
  does not establish held-out generalization.
- Chunk size, overlap, and table limits vary together; the experiment
  compares practical profiles rather than isolating chunk size.
- Timing measurements represent single sequential runs and may be
  affected by caching, network conditions, and server workload.
- Cloud resource measurements represent snapshots rather than peak
  utilization or isolated collection costs.
- Token-budget analysis uses embedding token counts rather than the
  eventual generation model tokenizer.
- Token-budget analysis is limited to the retrieved top 20 chunks.
  The small profile exhausts these results before filling the
  4096-token budget.
- Evidence availability and retrieval metrics do not establish
  generated-answer correctness.
- Canonical financial table formatting imperfections remain present.

## Reproducibility Artifacts

- `configs/experiments/`
- `notebooks/generate_embeddings_profiles.ipynb`
- `data/evaluation/golden_dataset.jsonl`
- `data/evaluation/manifest.json`
- `reports/experiments/phase9_dense_profiles_20261218T130142100688Z.json`
- `reports/experiments/phase9_dense_profiles_20261218T130142100688Z_analysis.json`

Raw filings, processed chunks, and embedding binaries remain excluded
from version control.
