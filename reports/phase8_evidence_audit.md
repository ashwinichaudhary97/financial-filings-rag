# Phase 8 - Evidence Audit and Benchmark Revision

## Objective

Investigated whether incomplete evidence annotations contributed
to the low dense retrieval scores measured in Phase 8.

## Audit

Reviewed 40 retrieved passages across five development questions
that lacked complete annotated evidence within the filtered top five.

- Q002: Genuine ranking failure; retrieved individual asset categories.
- Q003: Valid alternative evidence at rank 2.
- Q005: Genuine retrieval failure within the top 20.
- Q006: Genuine ranking failure; incomplete operating cash flow evidence.
- Q007: Valid alternative evidence at rank 2.

The audit also identified irrelevant table continuations and
wrong-period disclosures among highly ranked candidates.

## Dataset Revision

Golden dataset v2 retained all ten questions, expected answers,
scopes, calculations, tolerances, splits and original evidence.

Added three verified evidence alternatives containing five anchors:

- Q003: FY2022, physical page 22.
- Q005: FY2023, physical page 34.
- Q007: FY2025, physical page 38.

All 22 evidence anchors passed canonical validation.
Index evidence coverage remained 9/9 answerable questions.

## Revised Retrieval Results

| K | E01 Complete | E02 Complete | E01 MRR | E02 MRR |
|---|---:|---:|---:|---:|
| 1 | 11.11% | 11.11% | 0.2222 | 0.3333 |
| 3 | 33.33% | 44.44% | 0.3704 | 0.4815 |
| 5 | 44.44% | 66.67% | 0.3926 | 0.5037 |
| 10 | 77.78% | 88.89% | 0.4250 | 0.5196 |
| 20 | 88.89% | 88.89% | 0.4329 | 0.5275 |

Evidence recall and complete evidence rate were identical
because each answerable question contained one evidence group.

Metadata filtering improved complete evidence at K=5
by 22.22 percentage points on the revised benchmark.

Median retrieval latency remained 199.98 ms for E01
and 200.45 ms for E02.

## Fixed-Token-Budget Results

| Budget | E01 Complete | E02 Complete |
|---|---:|---:|
| 1024 | 22.22% | 33.33% |
| 2048 | 44.44% | 55.56% |
| 4096 | 77.78% | 88.89% |

Used ranked whole-chunk prefixes without truncation.
Embedding token counts served as a context-size proxy.

## Interpretation

The annotation revision increased the measured E02 complete
evidence rate at K=5 from 44.44% to 66.67%.

This was a measurement correction, not a retrieval improvement.

Original ranked candidates and latency measurements remained
unchanged. No new retrieval requests were executed.

Q005 remained unresolved within the top 20 for both experiments.

## Limitations

- Small, single-company development benchmark.
- Evidence alternatives were not exhaustive.
- New alternatives were discovered through development retrieval
  outputs and verified against canonical filing content.
- Table representation and temporal filtering weaknesses
  require controlled experiments.
- Embedding token counts do not represent actual LLM input tokens.
- Experiment execution still relied on inline scripts.

## Experiment Artifacts

- Original: experiments/phase8_dense_baseline_20261218T104132935542Z.json
- Revised: experiments/phase8_dense_rescore_dataset_v2_20261218T110231888069Z.json

The original baseline was preserved for traceability.
Dataset v2 results superseded v1 scores for subsequent
development retrieval comparisons.
