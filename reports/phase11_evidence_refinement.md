# Golden Evidence Refinement

## Method

Audited all 20 development questions against 12 canonical SEC filings.
Added independently sufficient evidence alternatives without changing questions,
expected answers, calculations, evidence groups or original annotations.
Replayed 200 saved rankings across ten retrieval configurations using both
dataset versions. All historical metrics were reproduced exactly.
No retrieval requests, model inference or index modifications were performed.

## Dataset validation

| Metric | v3 | v4 |
|---|---:|---:|
| Questions | 20 | 20 |
| Answerable questions | 19 | 19 |
| Evidence alternatives | 22 | 91 |
| Evidence anchors | 42 | 167 |
| Mapped anchors | 42/42 | 167/167 |
| Complete alternatives | 22/22 | 91/91 |
| Complete answerable questions | 19/19 | 19/19 |

Refined 14 questions. Preserved all original evidence alternatives.
Validated every canonical anchor and the candidate-to-golden round trip.

## Retrieval results

Complete evidence rates are percentages. MRR is measured at cutoff 20.

| Configuration | CE@5 v3 | CE@5 v4 | CE@10 v4 | CE@20 v4 | MRR v3 | MRR v4 |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 36.84 | 57.89 | 89.47 | 94.74 | 0.2661 | 0.4698 |
| Dense filtered | 47.37 | 73.68 | 94.74 | 94.74 | 0.3210 | 0.5268 |
| Sparse | 36.84 | 57.89 | 68.42 | 78.95 | 0.3086 | 0.4832 |
| Sparse filtered | 57.89 | 73.68 | 84.21 | 100.00 | 0.3944 | 0.5707 |
| Hybrid | 47.37 | 68.42 | 73.68 | 89.47 | 0.3365 | 0.6444 |
| Hybrid filtered | 63.16 | 84.21 | 89.47 | 100.00 | 0.4045 | 0.6924 |
| Reranked dense | 52.63 | 78.95 | 89.47 | 94.74 | 0.3724 | 0.5614 |
| Reranked sparse | 57.89 | 84.21 | 100.00 | 100.00 | 0.3777 | 0.5427 |
| Reranked hybrid | 63.16 | 78.95 | 94.74 | 100.00 | 0.3751 | 0.5386 |
| Reranked union | 57.89 | 78.95 | 94.74 | 100.00 | 0.3691 | 0.5269 |

## Findings and decisions

- Incomplete annotations substantially underestimated retrieval quality.
- Filtered hybrid CE@5 increased from 63.16% to 84.21% under corrected annotations.
- Filtered hybrid retrieved complete evidence for all 19 answerable questions at K=20.
- Filtered hybrid achieved the highest MRR@20 (0.6924).
- Cross-encoder reranking improved some cutoffs but reduced hybrid CE@5 and MRR.
- Retained filtered hybrid as the default and reranking as optional.
- Retained a top-20 candidate pool and top-five initial context baseline.

## Remaining limitations

- Q005: net income evidence first completed at rank 19; competing financial metrics ranked higher.
- Q008: cash-flow operands were distributed across chunks; evidence completed at rank 6.
- Q018: segment-level results competed with consolidated operating income; evidence completed at rank 12.
- Evidence alternatives are not exhaustive; cross-filing combinations were not fully enumerated.
- Results describe a small development set, not held-out generalization or answer accuracy.
- Annotation-driven score increases do not represent retrieval algorithm improvements.
- Historical benchmark paths were updated and statically validated, not rerun end to end.

## Reproducibility

- [Active dataset v4](../data/evaluation/golden_dataset.jsonl)
- [Active manifest](../data/evaluation/manifest.json)
- [Archived dataset v3](../data/evaluation/versions/v3/golden_dataset.jsonl)
- [Archived manifest v3](../data/evaluation/versions/v3/manifest.json)
- [Phase 10 retrieval results](experiments/phase10_hybrid_retrieval_20261218T133958037253Z.json)
- [Phase 11 reranking results](experiments/phase11_reranking_20261218T140550843104Z.json)
- [Offline annotation comparison](experiments/phase11_evidence_refinement_20261218T142803482598Z.json)

Evidence mappings are reproducible from the corresponding dataset and baseline_400
chunk artifacts using the existing evidence mapping implementation.
Dataset and mapping hashes are recorded in the offline comparison report.
