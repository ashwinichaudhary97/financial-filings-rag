"""Tests for golden dataset validation."""

import json

import pytest
from pydantic import ValidationError

from financial_filings_rag.evaluation import (
    CandidateAnchor,
    CandidateQuestion,
    ValidatedQuestion,
    resolve_anchor,
    resolve_question,
    validate_finalized_dataset,
)
from financial_filings_rag.storage import store_document


@pytest.fixture
def candidate():
    return {
        "question_id": "Q001",
        "question": "What were ABC's net sales in FY2024?",
        "scope": [{"ticker": "ABC", "fiscal_years": [2024]}],
        "question_type": "numerical",
        "reasoning_type": "lookup",
        "answerability": "answerable",
        "unanswerable_reason": None,
        "expected_answer": {
            "text": "USD 100 million",
            "values": [
                {
                    "label": "Net sales",
                    "value": 100,
                    "unit": "USD million",
                    "tolerance": 0,
                }
            ],
        },
        "calculation": None,
        "evidence_groups": [
            {
                "group_id": "G1",
                "requirement": "Reported net sales",
                "alternatives": [
                    {
                        "anchors": [
                            {
                                "accession_number": "test-accession",
                                "page_number": 1,
                                "evidence_text": "Net sales: 100",
                            }
                        ]
                    }
                ],
            }
        ],
        "split": "dev",
    }


def test_valid_candidate(candidate):
    question = CandidateQuestion.model_validate(candidate)
    assert question.model_dump() == candidate


def test_valid_resolved_question(candidate):
    anchor = candidate["evidence_groups"][0]["alternatives"][0]["anchors"][0]
    anchor.update(
        start_offset=0,
        end_offset=len(anchor["evidence_text"]),
        element_id=None,
    )

    question = ValidatedQuestion.model_validate(candidate)
    assert question.model_dump() == candidate


def test_unresolved_question_rejected(candidate):
    with pytest.raises(ValidationError):
        ValidatedQuestion.model_validate(candidate)


def test_invalid_offsets(candidate):
    anchor = candidate["evidence_groups"][0]["alternatives"][0]["anchors"][0]
    anchor.update(start_offset=0, end_offset=5, element_id=None)

    with pytest.raises(ValidationError, match="Offset length"):
        ValidatedQuestion.model_validate(candidate)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("question_id", "invalid"),
        ("question", " "),
        ("split", "test"),
        ("scope", []),
        ("evidence_groups", []),
        ("reasoning_type", "calculation"),
        ("unanswerable_reason", "Not disclosed"),
    ],
)
def test_invalid_question_fields(candidate, field, value):
    candidate[field] = value

    with pytest.raises(ValidationError):
        CandidateQuestion.model_validate(candidate)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("value", "100"),
        ("value", True),
        ("value", float("nan")),
        ("tolerance", -1),
    ],
)
def test_invalid_numerical_values(candidate, field, value):
    candidate["expected_answer"]["values"][0][field] = value

    with pytest.raises(ValidationError):
        CandidateQuestion.model_validate(candidate)


def test_unexpected_field(candidate):
    candidate["unexpected"] = True

    with pytest.raises(ValidationError):
        CandidateQuestion.model_validate(candidate)


def test_valid_unanswerable_question(candidate):
    candidate.update(
        answerability="unanswerable",
        unanswerable_reason="Requested information is not disclosed",
        expected_answer={
            "text": "Insufficient information in the corpus.",
            "values": [],
        },
        evidence_groups=[],
    )

    CandidateQuestion.model_validate(candidate)


def test_unanswerable_with_evidence_rejected(candidate):
    candidate.update(
        answerability="unanswerable",
        unanswerable_reason="Not disclosed",
    )

    with pytest.raises(ValidationError):
        CandidateQuestion.model_validate(candidate)


@pytest.fixture
def corpus():
    content = "Net sales: 100\n\nUnits: USD million"

    return {
        "test-accession": {
            "pages": [
                {
                    "number": 1,
                    "content": content,
                    "elements": [
                        {
                            "id": "element-1",
                            "content_start_offset": 0,
                            "content_end_offset": 14,
                        },
                        {
                            "id": "element-2",
                            "content_start_offset": 16,
                            "content_end_offset": len(content),
                        },
                    ],
                }
            ]
        }
    }


def test_exact_evidence_resolution(corpus):
    anchor = CandidateAnchor(
        accession_number="test-accession",
        page_number=1,
        evidence_text="Net sales: 100",
    )

    result = resolve_anchor(anchor, corpus)

    assert result.start_offset == 0
    assert result.end_offset == 14
    assert result.element_id == "element-1"
    assert result.evidence_text == anchor.evidence_text


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("accession_number", "missing", "Unknown accession"),
        ("page_number", 99, "Unknown physical page"),
        ("evidence_text", "Net sales: 200", "Evidence text not found"),
        ("evidence_text", "net sales: 100", "Evidence text not found"),
    ],
)
def test_invalid_evidence_location(corpus, field, value, message):
    data = {
        "accession_number": "test-accession",
        "page_number": 1,
        "evidence_text": "Net sales: 100",
    }
    data[field] = value

    with pytest.raises(ValueError, match=message):
        resolve_anchor(CandidateAnchor.model_validate(data), corpus)


@pytest.mark.parametrize(
    ("content", "evidence"),
    [
        ("Revenue Revenue", "Revenue"),
        ("aaaa", "aaa"),
    ],
)
def test_ambiguous_evidence(corpus, content, evidence):
    corpus["test-accession"]["pages"][0]["content"] = content

    anchor = CandidateAnchor(
        accession_number="test-accession",
        page_number=1,
        evidence_text=evidence,
    )

    with pytest.raises(ValueError, match="Ambiguous evidence"):
        resolve_anchor(anchor, corpus)


def test_cross_element_evidence(corpus):
    anchor = CandidateAnchor(
        accession_number="test-accession",
        page_number=1,
        evidence_text="100\n\nUnits",
    )

    result = resolve_anchor(anchor, corpus)

    assert result.start_offset == 11
    assert result.end_offset == 21
    assert result.element_id is None


def test_unicode_character_offsets(corpus):
    content = "\u20ac100 \u2014 Revenue"
    page = corpus["test-accession"]["pages"][0]
    page["content"] = content
    page["elements"] = []

    anchor = CandidateAnchor(
        accession_number="test-accession",
        page_number=1,
        evidence_text="Revenue",
    )

    result = resolve_anchor(anchor, corpus)

    assert result.start_offset == 7
    assert result.end_offset == 14
    assert content[result.start_offset : result.end_offset] == "Revenue"


def test_resolve_complete_question(candidate, corpus):
    question = CandidateQuestion.model_validate(candidate)
    original = question.model_dump()

    result = resolve_question(question, corpus)

    assert isinstance(result, ValidatedQuestion)

    anchor = result.evidence_groups[0].alternatives[0].anchors[0]
    assert anchor.element_id == "element-1"
    assert anchor.start_offset == 0
    assert anchor.end_offset == 14

    assert question.model_dump() == original


def test_resolution_error_identifies_question(candidate, corpus):
    candidate["evidence_groups"][0]["alternatives"][0]["anchors"][0][
        "evidence_text"
    ] = "Fabricated evidence"

    question = CandidateQuestion.model_validate(candidate)

    with pytest.raises(ValueError, match="Q001, group G1, anchor 1"):
        resolve_question(question, corpus)


@pytest.fixture
def finalized_files(candidate, tmp_path):
    """Create a self-contained finalized dataset and canonical corpus."""
    corpus_dir = tmp_path / "corpus"
    dataset_path = tmp_path / "golden_dataset.jsonl"
    manifest_path = tmp_path / "manifest.json"

    content = "Net sales: 100"

    metadata = {
        "accession_number": "test-accession",
        "ticker": "ABC",
        "fiscal_year": 2024,
        "source_url": "https://example.com/filing.htm",
        "source_sha256": "a" * 64,
        "parser": "sec2md",
        "parser_version": "test",
        "page_count": 1,
        "section_count": 1,
    }

    pages = [
        {
            "number": 1,
            "content": content,
            "elements": [
                {
                    "id": "element-1",
                    "content": content,
                    "content_start_offset": 0,
                    "content_end_offset": len(content),
                }
            ],
        }
    ]

    sections = [{"item": "ITEM 8", "pages": pages}]

    canonical_path = store_document(
        metadata,
        pages,
        sections,
        corpus_dir,
    )

    document = json.loads(canonical_path.read_text(encoding="utf-8"))

    corpus = {"test-accession": document}

    question = resolve_question(
        CandidateQuestion.model_validate(candidate),
        corpus,
    )

    dataset_path.write_text(
        question.model_dump_json() + "\n",
        encoding="utf-8",
    )

    source_fields = (
        "accession_number",
        "ticker",
        "fiscal_year",
        "source_url",
        "source_sha256",
        "canonical_sha256",
    )

    manifest = {
        "schema_version": 1,
        "dataset_version": "v1",
        "corpus_version": "v1",
        "storage_schema_version": 2,
        "parser": metadata["parser"],
        "parser_version": metadata["parser_version"],
        "question_count": 1,
        "split_counts": {"dev": 1, "heldout": 0},
        "sources": [{field: document["metadata"][field] for field in source_fields}],
    }

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    return dataset_path, manifest_path, corpus_dir


def test_valid_finalized_dataset(finalized_files):
    questions = validate_finalized_dataset(*finalized_files)

    assert len(questions) == 1
    assert isinstance(questions[0], ValidatedQuestion)
    assert questions[0].question_id == "Q001"


def test_duplicate_finalized_question_ids(finalized_files):
    dataset_path, _, _ = finalized_files

    original = dataset_path.read_text(encoding="utf-8")
    dataset_path.write_text(original * 2, encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate question IDs"):
        validate_finalized_dataset(*finalized_files)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("question_count", 2, "Manifest question count mismatch"),
        (
            "split_counts",
            {"dev": 0, "heldout": 1},
            "Manifest split counts mismatch",
        ),
        ("sources", [], "Manifest corpus membership mismatch"),
        (
            "parser_version",
            "incorrect",
            "Manifest parser metadata mismatch",
        ),
    ],
)
def test_invalid_finalized_manifest(finalized_files, field, value, message):
    _, manifest_path, _ = finalized_files

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest[field] = value

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        validate_finalized_dataset(*finalized_files)


def test_duplicate_manifest_sources(finalized_files):
    _, manifest_path, _ = finalized_files

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["sources"].append(manifest["sources"][0].copy())

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate manifest source accessions"):
        validate_finalized_dataset(*finalized_files)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("ticker", "XYZ", "Manifest source metadata mismatch"),
        (
            "canonical_sha256",
            "0" * 64,
            "Manifest canonical hash mismatch",
        ),
    ],
)
def test_invalid_manifest_source(finalized_files, field, value, message):
    _, manifest_path, _ = finalized_files

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["sources"][0][field] = value

    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        validate_finalized_dataset(*finalized_files)


@pytest.mark.parametrize("corruption", ["offsets", "element_id"])
def test_corrupted_finalized_anchor(finalized_files, corruption):
    dataset_path, _, _ = finalized_files

    question = json.loads(dataset_path.read_text(encoding="utf-8"))

    anchor = question["evidence_groups"][0]["alternatives"][0]["anchors"][0]

    if corruption == "offsets":
        anchor["start_offset"] += 1
        anchor["end_offset"] += 1
    else:
        anchor["element_id"] = "incorrect-element"

    dataset_path.write_text(
        json.dumps(question) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Resolved anchor mismatch"):
        validate_finalized_dataset(*finalized_files)
