"""Map canonical golden evidence to retained chunk content."""

import json
from collections import defaultdict
from pathlib import Path

from financial_filings_rag.chunking import get_chunk_pages
from financial_filings_rag.evaluation import ValidatedQuestion
from financial_filings_rag.table_context import normalize_evidence_text


def build_page_index(
    chunk_dir: Path,
) -> dict[tuple[str, int], list[dict]]:
    """Index normalized chunk content by filing and physical page."""
    index = defaultdict(list)
    seen_ids = set()
    paths = sorted(chunk_dir.glob("*.json"))

    if not paths:
        raise ValueError(f"No chunk artifacts found: {chunk_dir}")

    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))

        accession = payload["metadata"]["accession_number"]

        for record in payload["chunks"]:
            chunk_id = record["chunk_id"]

            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk ID: {chunk_id}")

            seen_ids.add(chunk_id)

            for page in get_chunk_pages(record):
                index[(accession, page["page"])].append(
                    {
                        "chunk_id": chunk_id,
                        "content": normalize_evidence_text(page["content"]),
                    }
                )

    return dict(index)


def map_question_evidence(
    question: ValidatedQuestion,
    page_index: dict,
) -> dict:
    """Map each canonical evidence anchor to matching chunk IDs."""
    groups = []

    for group in question.evidence_groups:
        alternatives = []

        for alternative in group.alternatives:
            anchors = []

            for anchor in alternative.anchors:
                evidence = normalize_evidence_text(anchor.evidence_text)

                candidates = page_index.get(
                    (
                        anchor.accession_number,
                        anchor.page_number,
                    ),
                    [],
                )

                matching_ids = sorted(
                    {
                        candidate["chunk_id"]
                        for candidate in candidates
                        if evidence in candidate["content"]
                    }
                )

                anchors.append(
                    {
                        "accession_number": anchor.accession_number,
                        "page_number": anchor.page_number,
                        "start_offset": anchor.start_offset,
                        "end_offset": anchor.end_offset,
                        "matching_chunk_ids": matching_ids,
                    }
                )

            alternatives.append({"anchors": anchors})

        groups.append(
            {
                "group_id": group.group_id,
                "alternatives": alternatives,
            }
        )

    return {
        "question_id": question.question_id,
        "answerability": question.answerability,
        "evidence_groups": groups,
    }


def evaluate_evidence(
    mapping: dict,
    retrieved_ids: set[str] | None = None,
) -> dict:
    """Evaluate evidence satisfaction across available chunks."""
    if mapping["answerability"] == "unanswerable":
        return {
            "complete": None,
            "satisfied_groups": 0,
            "total_groups": 0,
            "matched_anchors": 0,
            "total_anchors": 0,
        }

    group_results = []
    matched_anchors = 0
    total_anchors = 0

    for group in mapping["evidence_groups"]:
        alternative_results = []

        for alternative in group["alternatives"]:
            anchor_results = []

            for anchor in alternative["anchors"]:
                matches = set(anchor["matching_chunk_ids"])

                if retrieved_ids is not None:
                    matches &= retrieved_ids

                found = bool(matches)

                anchor_results.append(found)
                matched_anchors += found
                total_anchors += 1

            alternative_results.append(all(anchor_results))

        group_results.append(any(alternative_results))

    return {
        "complete": all(group_results),
        "satisfied_groups": sum(group_results),
        "total_groups": len(group_results),
        "matched_anchors": matched_anchors,
        "total_anchors": total_anchors,
    }


def map_dataset_evidence(
    dataset_path: Path,
    chunk_dir: Path,
) -> list[dict]:
    """Map a validated golden dataset to a chunk collection."""
    questions = [
        ValidatedQuestion.model_validate_json(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    page_index = build_page_index(chunk_dir)

    return [map_question_evidence(question, page_index) for question in questions]


def store_evidence_mapping(
    dataset_path: Path,
    chunk_dir: Path,
    destination: Path,
) -> None:
    """Persist evidence mappings with their exact input identities."""
    from hashlib import sha256

    paths = sorted(chunk_dir.glob("*.json"))

    if not paths:
        raise ValueError(f"No chunk artifacts found: {chunk_dir}")

    sources = []
    configurations = []

    for path in paths:
        raw = path.read_bytes()
        payload = json.loads(raw)

        configurations.append(
            {
                "chunking_config": payload["chunking_config"],
                "artifact_schema_version": payload["schema_version"],
                "chunker_version": payload["chunker_version"],
                "tokenizer_version": payload["tokenizer_version"],
            }
        )

        sources.append(
            {
                "accession_number": payload["metadata"]["accession_number"],
                "artifact_sha256": sha256(raw).hexdigest(),
                "chunk_count": payload["chunk_count"],
            }
        )

    configuration = configurations[0]

    if any(item != configuration for item in configurations):
        raise ValueError("Mixed chunk artifact configurations")

    payload = {
        "schema_version": 1,
        "dataset_sha256": sha256(dataset_path.read_bytes()).hexdigest(),
        **configuration,
        "sources": sources,
        "questions": map_dataset_evidence(
            dataset_path,
            chunk_dir,
        ),
    }

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists():
        existing = json.loads(destination.read_text(encoding="utf-8"))

        if existing != payload:
            raise ValueError(f"Conflicting evidence mapping: {destination}")

        print(f"Cached: {destination}")
        return

    with destination.open("x", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
        )
        file.write("\n")

    print(f"Stored: {destination}")
