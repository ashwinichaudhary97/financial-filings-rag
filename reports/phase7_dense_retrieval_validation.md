# Phase 7 - Vector Indexing and Dense Retrieval

## Vector database

- Qdrant Cloud with a dedicated dense collection.
- Named 384-dimensional vectors with cosine similarity.
- Indexed 560 chunks across four Apple annual filings.
- Preserved source metadata and deterministic chunk identifiers.
- Verified all indexed vectors and payloads against local artifacts.
- Confirmed idempotent upserts without duplicate points.
- Created keyword and integer indexes for ticker and filing year.

## Embedding compatibility

- Integrated revision-pinned BGE-small-en-v1.5 CPU inference.
- Preserved document and query encoding configurations.
- Resolved tokenizer dependency incompatibility.
- Verified exact equality of 1,120 native and enriched chunk records.
- Confirmed CPU/GPU cosine similarity above 0.9999 across four sampled documents.

## Performance observations

| Metric | Result |
| --- | ---: |
| Indexed points | 560 |
| Full indexing time | 5.489 s |
| Indexing throughput | 102.02 documents/s |
| CPU model loading | 13.23 s |
| Unfiltered retrieval latency | 209 ms |
| Filtered retrieval latency | 190 ms |

## Retrieval smoke test

Question: What was Apple's total revenue in fiscal year 2025?

Unfiltered retrieval returned one FY2025 chunk among five results.
Filtered retrieval returned five FY2025 chunks, including the correct
total net sales figure of $416,161 million at rank four.

## Limitations

- Retrieval quality has not been evaluated across the golden dataset.
- Latency observations represent individual diagnostic runs.
- CPU/GPU numerical consistency was verified on sampled documents.
- Metadata constraints were supplied manually.
- Filing-year filters may exclude valid comparative disclosures.
- Semantic ranking remains imperfect despite correct metadata filtering.

Formal retrieval evaluation is deferred to Phase 8.
