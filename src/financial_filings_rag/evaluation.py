"""Golden dataset schemas and validation."""

import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Generic, Literal, Self, TypeVar

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from financial_filings_rag.storage import compute_canonical_hash, validate_pages


def require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be blank")
    return value


NonBlankText = Annotated[str, AfterValidator(require_nonblank)]
Number = int | float


class SchemaModel(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class QuestionScope(SchemaModel):
    """Requested financial periods, not restricted source filing years."""

    ticker: NonBlankText
    fiscal_years: list[int] = Field(min_length=1)


class FinancialValue(SchemaModel):
    label: NonBlankText
    value: Number
    unit: NonBlankText


class ExpectedValue(FinancialValue):
    """Numerical value with absolute tolerance in the specified unit."""

    tolerance: Number = Field(ge=0)


class ExpectedAnswer(SchemaModel):
    text: NonBlankText
    values: list[ExpectedValue]


class Calculation(SchemaModel):
    formula: NonBlankText
    operands: list[FinancialValue] = Field(min_length=1)


class CandidateAnchor(SchemaModel):
    accession_number: NonBlankText
    page_number: int = Field(ge=1)
    evidence_text: NonBlankText


class ResolvedAnchor(CandidateAnchor):
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)
    element_id: NonBlankText | None

    @model_validator(mode="after")
    def validate_offsets(self) -> Self:
        if self.end_offset <= self.start_offset:
            raise ValueError("End offset must exceed start offset")

        if self.end_offset - self.start_offset != len(self.evidence_text):
            raise ValueError("Offset length does not match evidence text")

        return self


AnchorType = TypeVar("AnchorType", bound=CandidateAnchor)


class EvidenceAlternative(SchemaModel, Generic[AnchorType]):
    """All anchors within an alternative are required."""

    anchors: list[AnchorType] = Field(min_length=1)


class EvidenceGroup(SchemaModel, Generic[AnchorType]):
    """Any verified alternative can satisfy this evidence group."""

    group_id: NonBlankText
    requirement: NonBlankText
    alternatives: list[EvidenceAlternative[AnchorType]] = Field(min_length=1)


class GoldenQuestion(SchemaModel, Generic[AnchorType]):
    question_id: str = Field(pattern=r"^Q[0-9]{3,}$")
    question: NonBlankText
    scope: list[QuestionScope] = Field(min_length=1)
    question_type: Literal["numerical", "descriptive", "mixed"]
    reasoning_type: Literal["lookup", "comparison", "calculation", "synthesis"]
    answerability: Literal["answerable", "unanswerable"]
    unanswerable_reason: NonBlankText | None
    expected_answer: ExpectedAnswer
    calculation: Calculation | None
    evidence_groups: list[EvidenceGroup[AnchorType]]
    split: Literal["dev", "heldout"]

    @model_validator(mode="after")
    def validate_consistency(self) -> Self:
        group_ids = [group.group_id for group in self.evidence_groups]

        if len(group_ids) != len(set(group_ids)):
            raise ValueError("Duplicate evidence group IDs")

        if self.answerability == "unanswerable":
            if self.unanswerable_reason is None:
                raise ValueError("Unanswerable reason is required")

            if (
                self.evidence_groups
                or self.expected_answer.values
                or self.calculation is not None
            ):
                raise ValueError(
                    "Unanswerable questions cannot contain "
                    "gold evidence, numerical answers or calculations"
                )

            return self

        if self.unanswerable_reason is not None:
            raise ValueError("Answerable questions cannot have an unanswerable reason")

        if not self.evidence_groups:
            raise ValueError("Answerable questions require evidence")

        if (
            self.question_type in {"numerical", "mixed"}
            and not self.expected_answer.values
        ):
            raise ValueError("Structured numerical answers are required")

        if self.reasoning_type == "calculation" and self.calculation is None:
            raise ValueError("Calculation metadata is required")

        return self


CandidateQuestion = GoldenQuestion[CandidateAnchor]
ValidatedQuestion = GoldenQuestion[ResolvedAnchor]


def load_canonical_corpus(corpus_dir: Path) -> dict[str, dict]:
    """Load canonical filings and verify their stored integrity."""

    corpus = {}

    for path in sorted(corpus_dir.glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        metadata = document["metadata"]
        pages = document["pages"]
        accession = metadata["accession_number"]

        if accession in corpus:
            raise ValueError(f"Duplicate accession: {accession}")

        if path.stem != accession:
            raise ValueError(f"Accession filename mismatch: {path}")

        if metadata["storage_schema_version"] != 2:
            raise ValueError(f"Unsupported storage schema: {accession}")

        if metadata["page_count"] != len(pages):
            raise ValueError(f"Page count mismatch: {accession}")

        validate_pages(pages)

        if compute_canonical_hash(pages) != metadata["canonical_sha256"]:
            raise ValueError(f"Canonical hash mismatch: {accession}")

        corpus[accession] = document

    if not corpus:
        raise ValueError(f"No canonical filings found: {corpus_dir}")

    return corpus


def resolve_anchor(
    anchor: CandidateAnchor,
    corpus: dict[str, dict],
) -> ResolvedAnchor:
    """Resolve an exact evidence quote to canonical character offsets."""

    accession = anchor.accession_number
    location = f"{accession}, physical page {anchor.page_number}"

    if accession not in corpus:
        raise ValueError(f"Unknown accession: {accession}")

    page = next(
        (
            page
            for page in corpus[accession]["pages"]
            if page["number"] == anchor.page_number
        ),
        None,
    )

    if page is None:
        raise ValueError(f"Unknown physical page: {location}")

    content = page["content"]
    evidence = anchor.evidence_text

    start = content.find(evidence)

    if start == -1:
        raise ValueError(f"Evidence text not found: {location}")

    if content.find(evidence, start + 1) != -1:
        raise ValueError(f"Ambiguous evidence text: {location}")

    end = start + len(evidence)

    containing_elements = [
        element["id"]
        for element in page["elements"]
        if element["content_start_offset"] is not None
        and element["content_end_offset"] is not None
        and element["content_start_offset"] <= start
        and end <= element["content_end_offset"]
    ]

    element_id = containing_elements[0] if len(containing_elements) == 1 else None

    return ResolvedAnchor(
        **anchor.model_dump(),
        start_offset=start,
        end_offset=end,
        element_id=element_id,
    )


def resolve_question(
    question: CandidateQuestion,
    corpus: dict[str, dict],
) -> ValidatedQuestion:
    """Resolve every evidence anchor in a candidate question."""

    resolved = question.model_dump()

    for group in resolved["evidence_groups"]:
        for alternative in group["alternatives"]:
            anchors = []

            for index, anchor_data in enumerate(alternative["anchors"]):
                try:
                    anchor = CandidateAnchor.model_validate(anchor_data)
                    result = resolve_anchor(anchor, corpus)
                except ValueError as error:
                    raise ValueError(
                        f"{question.question_id}, "
                        f"group {group['group_id']}, "
                        f"anchor {index + 1}: {error}"
                    ) from error

                anchors.append(result.model_dump())

            alternative["anchors"] = anchors

    return ValidatedQuestion.model_validate(resolved)


def validate_finalized_dataset(
    dataset_path: Path,
    manifest_path: Path,
    corpus_dir: Path,
) -> list[ValidatedQuestion]:
    """Verify finalized dataset structure and canonical source integrity."""
    corpus = load_canonical_corpus(corpus_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    versions = {
        "schema_version": 1,
        "storage_schema_version": 2,
    }

    for field, expected in versions.items():
        if manifest.get(field) != expected:
            raise ValueError(f"Unsupported manifest {field}")

    for field in ("dataset_version", "corpus_version"):
        value = manifest.get(field)

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Invalid manifest {field}")

    questions = [
        ValidatedQuestion.model_validate_json(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
    ]

    if not questions:
        raise ValueError("Empty golden dataset")

    question_ids = [question.question_id for question in questions]

    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question IDs")

    if manifest["question_count"] != len(questions):
        raise ValueError("Manifest question count mismatch")

    counts = Counter(question.split for question in questions)

    split_counts = {
        "dev": counts["dev"],
        "heldout": counts["heldout"],
    }

    if manifest["split_counts"] != split_counts:
        raise ValueError("Manifest split counts mismatch")

    sources = manifest["sources"]
    accessions = [source["accession_number"] for source in sources]

    if len(accessions) != len(set(accessions)):
        raise ValueError("Duplicate manifest source accessions")

    if set(accessions) != set(corpus):
        raise ValueError("Manifest corpus membership mismatch")

    source_fields = (
        "accession_number",
        "ticker",
        "fiscal_year",
        "source_url",
        "source_sha256",
    )

    for source in sources:
        accession = source["accession_number"]
        document = corpus[accession]
        metadata = document["metadata"]

        for field in source_fields:
            if source[field] != metadata[field]:
                raise ValueError(
                    f"Manifest source metadata mismatch: {accession}, {field}"
                )

        for field in ("parser", "parser_version"):
            if manifest[field] != metadata[field]:
                raise ValueError(
                    f"Manifest parser metadata mismatch: {accession}, {field}"
                )

        if source["canonical_sha256"] != compute_canonical_hash(document["pages"]):
            raise ValueError(f"Manifest canonical hash mismatch: {accession}")

    for question in questions:
        for group in question.evidence_groups:
            for alternative in group.alternatives:
                for anchor in alternative.anchors:
                    candidate = CandidateAnchor(
                        accession_number=anchor.accession_number,
                        page_number=anchor.page_number,
                        evidence_text=anchor.evidence_text,
                    )

                    try:
                        resolved = resolve_anchor(candidate, corpus)
                    except ValueError as error:
                        raise ValueError(
                            f"{question.question_id}, group {group.group_id}: {error}"
                        ) from error

                    if resolved != anchor:
                        raise ValueError(
                            f"Resolved anchor mismatch: "
                            f"{question.question_id}, "
                            f"group {group.group_id}, "
                            f"{anchor.accession_number}, "
                            f"physical page {anchor.page_number}"
                        )

    return questions
