# Phase 6 - Dense embedding generation

## Implementation

- Generated dense embeddings using BAAI/bge-small-en-v1.5 through LangChain HuggingFace and Sentence Transformers.
- Pinned model revision to 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a.
- Used configuration-driven document and query encoding with L2 normalization.
- Executed corpus embedding generation on a single Kaggle Tesla T4 GPU.
- Preserved document identifiers and recorded artifact checksums, model configuration and runtime versions.

## Validation results

| Metric | Result |
|---|---:|
| Documents embedded | 560 |
| Embedding dimensions | 384 |
| Vector precision | Float32 |
| Maximum sequence length | 512 |
| Maximum document tokens | 505 |
| Exact tokenizer count matches | 560/560 |
| Oversized documents | 0 |
| Non-finite vector values | 0 |
| Minimum L2 norm | 0.9999999 |
| Maximum L2 norm | 1.0000001 |
| Embedding generation time | 5.396 seconds |
| Throughput | 103.78 documents/second |
| Peak PyTorch-allocated GPU memory | 0.419 GiB |
| Raw vector matrix size | 0.82 MiB |
| Compressed artifact size | 0.776 MiB |

## Artifact integrity

- Verified vector serialization round-trip.
- Verified document identifier ordering and uniqueness.
- Verified source document and embedding artifact checksums.
- Confirmed local embedding configuration matched the generation manifest.

## Reproduction

- Configuration: configs/embedding.json
- Notebook: notebooks/generate_embeddings.ipynb
- Local artifacts: data/embeddings/v1/ (Git-ignored)

## Limitations

- Evaluated the enriched chunking configuration on four Apple 10-K filings.
- Native chunking baseline embeddings remained pending.
- CPU query inference compatibility and retrieval effectiveness remained unverified.
- Performance measurements represented one GPU execution, excluding model loading.
- Cleaned notebook required independent end-to-end execution verification.
