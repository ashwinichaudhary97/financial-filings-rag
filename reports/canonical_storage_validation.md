# Canonical Storage Validation

## Storage contract

Migrated the parsed SEC filings from three separate JSON files to a single
JSON document per accession. Preserved the original v1 files, parser
metadata, native physical pages, elements and sections.

- Storage schema version: 2
- Parser schema version: 1
- Parser: SEC2MD 0.1.25
- Canonical content: ordered physical page numbers and exact page text
- Canonical hash: deterministic SHA-256
- Evidence coordinates: zero-based, page-relative character offsets with
  exclusive end offsets

## Migration results

| Fiscal year | Pages | Sections | Elements |
| --- | ---: | ---: | ---: |
| 2022 | 60 | 22 | 301 |
| 2023 | 60 | 23 | 293 |
| 2024 | 59 | 23 | 296 |
| 2025 | 60 | 23 | 293 |
| Total | 239 | 91 | 1183 |

- Migrated all four Apple annual filings without reparsing.
- Preserved all native page and section structures exactly.
- Preserved all existing metadata fields.
- Validated all 1183 physical-page element offsets.
- Verified deterministic canonical hashes.
- Verified migration idempotency without file rewrites.
- Verified conflict rejection without overwriting existing documents.
- Reconstructed all 239 native Page and 91 native Section objects with
  exact serialized round-trip equality.
- Verified that fresh parsing reproduced all four migrated documents
  using the shared storage implementation.

## Section mapping investigation

| Mapping result | Count |
| --- | ---: |
| Section-specific page entries | 285 |
| Identical physical-page content | 16 |
| Unique physical-page substring | 5 |
| Unmatched section-page content | 264 |
| Section element entries | 1144 |
| Matching element IDs and content | 1144 |

Section-specific page content frequently differed from canonical physical
page content. All observed section element entries retained matching
physical-page element IDs and content.

Preserved native sections without transformation. Retained physical-page
content and offsets as the canonical evidence coordinates.

## Regression tests

Added six storage regression tests covering canonical hashing, invalid
offsets, duplicate page numbers, lossless storage, idempotency and
conflict protection.

All seven local tests passed, including the existing package smoke test.
Ruff linting and formatting checks passed.

## Validation limitations

Validation covered four Apple filings under the installed parser version.
Exact section boundaries, cross-version parser compatibility and native
chunking compatibility were not established.

The migration read v1 files without modifying them. Historical byte-level
integrity was not independently verified using pre-migration file hashes.

Table normalization and section-aware chunking remained deferred.
