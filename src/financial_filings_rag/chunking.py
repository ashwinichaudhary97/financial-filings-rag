"""Generate and persist SEC2MD filing chunks."""

import json
from importlib.metadata import version
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from sec2md import chunk_pages
from sec2md.models import Page
from tokenizers import Tokenizer

from financial_filings_rag.element_alignment import (
    prepare_chunking_pages,
)
from financial_filings_rag.evaluation import load_canonical_corpus
from financial_filings_rag.table_context import (
    group_rendered_pages,
    render_chunk_blocks,
    render_chunk_pages,
)
from financial_filings_rag.token_budget import (
    OVERFLOW_POLICY_VERSION,
    split_rendered_blocks,
)


def load_chunking_config(config_path: Path) -> dict:
    """Load the chunking configuration."""
    return json.loads(config_path.read_text(encoding="utf-8"))


def load_tokenizer(model_id: str):
    """Load an untruncated tokenizer for length measurement."""
    tokenizer = Tokenizer.from_pretrained(model_id)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def create_chunk_id(
    metadata: dict,
    config: dict,
    chunker_version: str,
    chunk_index: int,
    embedding_text: str,
) -> str:
    """Generate a deterministic UUID for a filing chunk."""
    identity = {
        "accession_number": metadata["accession_number"],
        "canonical_sha256": metadata["canonical_sha256"],
        "chunking_config": config,
        "chunker_version": chunker_version,
        "chunk_index": chunk_index,
        "embedding_text": embedding_text,
    }

    serialized = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )

    return str(
        uuid5(
            NAMESPACE_URL,
            f"financial-filings-rag:{serialized}",
        )
    )


def get_chunk_pages(record: dict) -> list[dict]:
    """Return the page-specific content used for retrieval."""
    if "rendered_pages" in record:
        return record["rendered_pages"]

    return record["native_chunk"]["pages"]


def get_chunk_content(record: dict) -> str:
    """Return the effective chunk content."""
    if "rendered_pages" not in record:
        return record["native_chunk"]["content"]

    return "\n\n".join(page["content"] for page in get_chunk_pages(record))


def get_embedding_text(record: dict) -> str:
    """Return the exact text used for embedding."""
    native = record["native_chunk"]

    if "rendered_pages" not in record:
        return native["embedding_text"]

    content = get_chunk_content(record)
    header = native["header"]

    return f"{header}\n\n{content}" if header else content


def generate_chunks(
    document: dict,
    config: dict,
    tokenizer,
) -> list[dict]:
    """Generate native or context-preserving filing chunks."""
    metadata = document["metadata"]
    settings = config["chunker"]
    chunker_version = version("sec2md")
    max_length = config["embedding"]["max_sequence_length"]

    strategy = config.get("rendering", {}).get("strategy", "native")

    if strategy not in {
        "native",
        "canonical_table_context",
    }:
        raise ValueError(f"Unsupported rendering strategy: {strategy}")

    prepared_pages, alignment_report = prepare_chunking_pages(document["pages"])

    if alignment_report["unresolved"]:
        raise ValueError(
            f"Unresolved chunking elements: {metadata['accession_number']}"
        )

    pages = [Page.model_validate(page) for page in prepared_pages]

    canonical_elements = {
        element["id"]: element
        for page in prepared_pages
        for element in page["elements"]
    }

    header = settings["header_template"].format(**metadata)

    chunks = chunk_pages(
        pages,
        chunk_size=settings["chunk_size"],
        chunk_overlap=settings["chunk_overlap"],
        max_table_tokens=settings["max_table_tokens"],
        header=header,
    )

    if not chunks:
        raise ValueError(f"No chunks generated: {metadata['accession_number']}")

    records = []

    for chunk in chunks:
        native = chunk.model_dump(mode="json")
        native["tags"] = sorted(native["tags"])

        record = {"native_chunk": native}

        if strategy == "canonical_table_context":
            record["rendered_pages"] = render_chunk_pages(
                native,
                canonical_elements,
            )

        records.append(record)

    texts = [get_embedding_text(record) for record in records]

    encodings = tokenizer.encode_batch(
        texts,
        add_special_tokens=True,
    )

    validated_records = []

    for record, text, encoding in zip(records, texts, encodings, strict=True):
        native = record["native_chunk"]
        index = native["index"]

        if not get_chunk_content(record).strip():
            raise ValueError(f"Empty chunk: {metadata['accession_number']}:{index}")

        candidates = [record]

        if len(encoding.ids) > max_length:
            if strategy != "canonical_table_context":
                raise ValueError(
                    f"Oversized native chunk: {metadata['accession_number']}:{index}"
                )

            try:
                fragments = split_rendered_blocks(
                    render_chunk_blocks(native, canonical_elements),
                    native["header"],
                    tokenizer,
                    max_length,
                )
            except ValueError as error:
                raise ValueError(
                    f"Overflow splitting failed: "
                    f"{metadata['accession_number']}:{index}: {error}"
                ) from error

            candidates = [
                {
                    "native_chunk": native,
                    "rendered_pages": group_rendered_pages(blocks),
                    "overflow_fragment": {
                        "policy_version": OVERFLOW_POLICY_VERSION,
                        "fragment_index": fragment_index,
                        "fragment_count": len(fragments),
                        "blocks": blocks,
                    },
                }
                for fragment_index, blocks in enumerate(fragments)
            ]

        for candidate in candidates:
            candidate_text = get_embedding_text(candidate)

            token_count = (
                len(encoding.ids)
                if candidate is record
                else len(
                    tokenizer.encode(
                        candidate_text,
                        add_special_tokens=True,
                    ).ids
                )
            )

            if token_count > max_length:
                raise ValueError(
                    f"Oversized chunk: "
                    f"{metadata['accession_number']}:{index} "
                    f"({token_count} > {max_length})"
                )

            identity_config = config

            if "overflow_fragment" in candidate:
                identity_config = {
                    **config,
                    "overflow_policy_version": OVERFLOW_POLICY_VERSION,
                    "overflow_fragment_index": candidate["overflow_fragment"][
                        "fragment_index"
                    ],
                }

            candidate["chunk_id"] = create_chunk_id(
                metadata=metadata,
                config=identity_config,
                chunker_version=chunker_version,
                chunk_index=index,
                embedding_text=candidate_text,
            )

            candidate["embedding_token_count"] = token_count
            validated_records.append(candidate)

    return validated_records


def chunk_corpus(
    corpus_dir: Path,
    config_path: Path,
    output_dir: Path,
) -> None:
    """Generate and persist chunks for a canonical filing corpus."""
    config = load_chunking_config(config_path)
    corpus = load_canonical_corpus(corpus_dir)

    tokenizer = load_tokenizer(config["embedding"]["model_id"])

    output_dir.mkdir(parents=True, exist_ok=True)

    for accession, document in corpus.items():
        records = generate_chunks(
            document,
            config,
            tokenizer,
        )

        schema_version = 3 if "rendered_pages" in records[0] else 2

        payload = {
            "schema_version": schema_version,
            "metadata": document["metadata"],
            "chunking_config": config,
            "chunker_version": version("sec2md"),
            "tokenizer_version": version("tokenizers"),
            "chunk_count": len(records),
            "chunks": records,
        }

        destination = output_dir / f"{accession}.json"

        if destination.exists():
            existing = json.loads(destination.read_text(encoding="utf-8"))

            if existing != payload:
                raise ValueError(f"Conflicting chunk artifact: {destination}")

            print(f"Cached: {accession}")
            continue

        with destination.open("x", encoding="utf-8") as file:
            json.dump(
                payload,
                file,
                ensure_ascii=False,
                indent=2,
            )
            file.write("\n")

        print(f"Chunked: {accession} | {len(records)} chunks")
