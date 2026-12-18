# Phase 8 - Dense Retrieval Baseline

## Experimental setup

- Corpus: four Apple annual filings covering FY2022-2025.
- Collection: financial_filings_rag_dense_v1.
- Indexed chunks: 560 context-preserving chunks.
- Embeddings: revision-pinned BGE-small-en-v1.5.
- Evaluation: ten development questions, including nine answerable questions.
- E01: unfiltered dense retrieval.
- E02: dense retrieval with query-derived metadata constraints.
- Retrieval depth: 20 chunks per question.
- Evidence metrics excluded the unanswerable question.

## Ranked retrieval results

| K | E01 Recall | E02 Recall | E01 MRR | E02 MRR |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.1111 | 0.1111 | 0.2222 | 0.3333 |
| 3 | 0.2222 | 0.2222 | 0.3148 | 0.3704 |
| 5 | 0.3333 | 0.4444 | 0.3370 | 0.3926 |
| 10 | 0.5556 | 0.7778 | 0.3509 | 0.4270 |
| 20 | 0.8889 | 0.8889 | 0.3640 | 0.4339 |

Complete Evidence Rate equaled Evidence Recall because each
answerable question contained one required evidence group.

MRR measured the first retrieved chunk matching any annotated
evidence anchor, rather than the first complete evidence set.

## Fixed token budget results

| Budget | E01 Recall | E02 Recall |
| --- | ---: | ---: |
| 1024 | 0.1111 | 0.1111 |
| 2048 | 0.3333 | 0.3333 |
| 4096 | 0.5556 | 0.7778 |

Token budgets used embedding token counts and retained a ranked
prefix of whole chunks without truncation.

## Latency

| Metric | E01 | E02 |
| --- | ---: | ---: |
| Median | 199.98 ms | 200.45 ms |
| P95 | 211.13 ms | 221.70 ms |

Model and vector store initialization took 10.59 seconds.
Initialization was excluded from retrieval latency.

## Findings

- Metadata filtering improved Recall@5 by 11.11 percentage points.
- Metadata filtering improved Recall@10 by 22.22 percentage points.
- Complete evidence coverage remained unchanged at K=20.
- Four questions improved in first complete evidence rank.
- No first-complete-evidence-rank regression was observed.
- Services revenue evidence improved from rank 18 to rank 6.
- Free cash flow evidence improved from rank 15 to rank 5.
- At a 4096-token budget, filtering improved complete evidence
  retrieval from five to seven answerable questions.

## Observed failure

Q005 requested a comparison of FY2022 and FY2023 net income.

Both annotated evidence anchors were available in indexed chunks
but absent from the top 20 results in both experiments.

The inspected top five results included partial financial
highlights, other income, income taxes, sales disclosures and
unrelated product announcements.

Classification: F02 - retrieval failure against annotated evidence.

Equivalent unannotated evidence outside the inspected passages
was not ruled out.

## Limitations

- Results represent a single-company development pilot.
- Company filtering effectiveness cannot be isolated with one company.
- Fiscal-year extraction supports explicit year expressions only.
- Later filing years were retained to preserve comparative disclosures.
- Evidence scoring depends on annotated source anchors.
- Token budgets use embedding tokens rather than generation tokens.
- Latency estimates are based on ten queries per configuration.
- Metadata extraction overhead was excluded from retrieval latency.
- Native and enriched chunk retrieval quality was not compared.
- Generation accuracy and abstention were not evaluated.

## Experiment artifacts

- experiments/phase8_dense_baseline_20261218T104132935542Z.json
- experiments/phase8_dense_baseline_20261218T104132935542Z_analysis.json

The dense baseline was retained without question-specific tuning.
Hybrid retrieval and reranking were deferred to subsequent phases.
