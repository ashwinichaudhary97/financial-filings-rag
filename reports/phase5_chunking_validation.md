# Phase 5 - Chunking and Document Preparation

## Objective

Prepared retrieval-ready financial filing chunks with deterministic
identifiers, source provenance, preserved financial context, and
embedding-compatible input lengths.

## Corpus

- Company: Apple Inc. (AAPL)
- Fiscal years: 2022-2025
- Filings: 4 annual reports
- Physical pages: 239
- Canonical elements: 1,183
- Golden dataset: 10 development questions
- Answerable questions: 9
- Unanswerable questions: 1
- Annotated evidence anchors: 17

## Configuration

| Parameter | Native v1 | Enriched v2 |
|---|---|---|
| Chunker | SEC2MD 0.1.25 | SEC2MD 0.1.25 |
| Chunk size | 400 | 400 |
| Chunk overlap | 50 | 50 |
| Maximum table tokens | 480 | 460 |
| Rendering | Native | Canonical table context |
| Embedding model | BAAI/bge-small-en-v1.5 | BAAI/bge-small-en-v1.5 |
| Maximum embedding length | 512 | 512 |

Native chunking budgets represent SEC2MD token estimates.
Embedding lengths were measured using the BGE tokenizer with
special tokens included and truncation disabled.

## Financial Context Investigation

Identified two financial context preservation issues:

1. Native table minification replaced the second input line,
   removing financial statement titles in affected tables.
2. Split table continuations omitted comparative year headers
   and financial units.

Inspected canonical elements, native split elements, table blocks,
and the installed SEC2MD implementation to isolate the causes.

Implemented context-preserving rendering using native split element
content and canonical parent table headers. Preserved native chunk
artifacts and source documents without modifying SEC2MD internals.

Reduced the maximum table token budget from 480 to 460 after
context restoration produced three oversized embedding inputs.

## Validation Results

| Metric | Native v1 | Enriched v2 |
|---|---:|---:|
| Total chunks | 560 | 560 |
| Table-containing chunks | 258 | 263 |
| Average embedding tokens | 386.97 | 388.44 |
| Maximum embedding tokens | 502 | 505 |
| Oversized chunks | 0 | 0 |
| Empty chunks | 0 | 0 |
| Matched evidence anchors | 11/17 | 17/17 |
| Satisfied evidence groups | 3/9 | 9/9 |
| Complete answerable questions | 3/9 | 9/9 |
| Complete evidence coverage | 33.33% | 100.00% |

Improved complete annotated evidence coverage by 66.67 percentage
points with no increase in chunk count and approximately 0.38%
higher average embedding input length.

Applied identical whitespace-normalized evidence matching rules
to both configurations. Preserved the golden dataset unchanged.

Evidence coverage measured availability within the prepared chunk
collection, not retrieval accuracy or generated answer correctness.

## Reproducibility and Provenance

- Generated deterministic UUIDs from canonical source identity,
  chunking configuration, chunker version, index, and embedding text.
- Preserved filing metadata, physical pages, printed page mappings,
  and native element references.
- Verified native baseline regeneration compatibility.
- Generated 560 unique enriched chunk identifiers with no
  collisions against the native baseline.
- Persisted evidence mappings bound to dataset and chunk artifact
  SHA-256 hashes.
- Verified deterministic evidence mapping regeneration.

## LangChain Integration

Implemented an iterator-based LangChain Document adapter supporting
both chunking configurations.

Validated all 1,120 document conversions for identifier preservation,
embedding text consistency, source metadata, page attribution,
token counts, and serialization round-trip consistency.

Verified compatibility with LangChain Core 1.9.5, Pydantic 2.14.4,
SEC2MD 0.1.25, and Tokenizers 1.0.0.

## Automated Tests

Added 20 regression tests covering deterministic chunk identifiers,
effective content access, table context restoration, evidence
satisfaction semantics, and LangChain Document conversion.

All 67 automated tests passed locally.

## Selected Configuration

Selected enriched v2 for initial embedding generation while
retaining native v1 for comparative retrieval experiments.

| Component | Location |
|---|---|
| Native configuration | configs/chunking.json |
| Enriched configuration | configs/chunking_v2.json |
| Native artifacts | data/processed/chunks/v2/ |
| Enriched artifacts | data/processed/chunks/v3/ |
| Evidence mappings | data/processed/evidence_mappings/ |

## Known Limitations

- Evidence coverage was evaluated on one company and nine
  answerable development questions.
- Retrieval performance and cross-company generalization
  remain unmeasured.
- Individual evidence anchors spanning multiple chunks are
  not yet supported by the matcher.
- Table rendering assumes one source element per table block
  and recognizable Markdown headers for continuation enrichment.
- Four narrative audit elements were classified as tables
  without conventional Markdown headers.
- Repeated cover-page content remains in the prepared chunks.
- Tokenizer model revision remains unpinned.
- Retrieval-time evidence mapping freshness validation remains
  pending.
- Embedding token limits do not establish reranker input
  compatibility.

## Outcome

Completed financial context-preserving chunking, golden evidence
mapping, and LangChain Document preparation for the initial corpus.

Prepared the document collection for embedding generation.
