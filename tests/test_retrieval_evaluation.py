from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document
from langchain_qdrant import RetrievalMode

from financial_filings_rag.retrieval_evaluation import (
    HYBRID_EXPERIMENTS,
    get_experiment_definitions,
    run_dense_experiments,
    run_hybrid_experiments,
    run_retrieval_experiments,
)


@pytest.fixture
def arguments():
    document = Document(
        id="chunk-1",
        page_content="Microsoft financial results",
        metadata={
            "ticker": "MSFT",
            "company": "Microsoft Corporation",
            "fiscal_year": 2024,
            "pages": [10],
            "embedding_token_count": 100,
        },
    )

    questions = [
        SimpleNamespace(
            question_id=f"Q{index + 1:03}",
            question=f"Microsoft FY2024 financial question {index}",
            answerability="answerable",
        )
        for index in range(6)
    ]

    mappings = {
        question.question_id: {
            "answerability": "answerable",
            "evidence_groups": [
                {
                    "alternatives": [
                        {
                            "anchors": [
                                {
                                    "matching_chunk_ids": [document.id],
                                }
                            ]
                        }
                    ]
                }
            ],
        }
        for question in questions
    }

    return {
        "documents": [document],
        "questions": questions,
        "mappings": mappings,
        "qdrant_config": {
            "collection_name": "hybrid_test",
            "metadata_payload_key": "metadata",
        },
        "cutoffs": [1, 3, 5],
    }


@pytest.fixture
def retrieved(arguments):
    document = arguments["documents"][0]

    result = Document(
        page_content=document.page_content,
        metadata={
            **document.metadata,
            "_id": document.id,
        },
    )

    return [(result, 0.75)]


def test_experiment_definitions():
    definitions = get_experiment_definitions()

    assert list(definitions) == [
        "E01",
        "E02",
        "E03",
        "E04",
        "E05",
        "E06",
    ]

    assert definitions["E01"]["retrieval_mode"] == "dense"
    assert definitions["E03"]["retrieval_mode"] == "sparse"
    assert definitions["E05"]["retrieval_mode"] == "hybrid"

    for index, definition in enumerate(definitions.values()):
        assert definition["metadata_filtering"] == bool(index % 2)


def test_six_experiment_rotation(arguments, retrieved):
    retrieve = Mock(return_value=retrieved)

    experiments = run_retrieval_experiments(
        retrieve=retrieve,
        configurations=HYBRID_EXPERIMENTS,
        **arguments,
    )

    assert retrieve.call_count == 36
    assert len(experiments) == 6

    for index, question in enumerate(arguments["questions"]):
        expected = HYBRID_EXPERIMENTS[index:] + HYBRID_EXPERIMENTS[:index]

        calls = retrieve.call_args_list[index * 6 : (index + 1) * 6]

        for position, (configuration, call) in enumerate(
            zip(expected, calls, strict=True), 1
        ):
            experiment_id, mode, filtered = configuration

            query, actual_mode, k, query_filter = call.args

            assert query == question.question
            assert actual_mode == mode
            assert k == 5
            assert (query_filter is not None) == filtered

            row = experiments[experiment_id]["questions"][index]

            assert row["execution_position"] == position
            assert row["question_id"] == question.question_id
            assert row["result_count"] == 1
            assert row["retrieved"][0]["rank"] == 1

    for experiment in experiments.values():
        assert experiment["summary"]["question_count"] == 6
        assert experiment["summary"]["answerable_count"] == 6

        assert experiment["summary"]["metrics"]["5"]["complete_evidence_rate"] == 1.0


def test_short_and_empty_results(arguments, retrieved):
    def retrieve(query, mode, k, query_filter):
        if mode == RetrievalMode.SPARSE:
            return []

        return retrieved

    experiments = run_retrieval_experiments(
        retrieve=retrieve,
        configurations=HYBRID_EXPERIMENTS,
        **arguments,
    )

    for experiment_id in ("E03", "E04"):
        experiment = experiments[experiment_id]

        assert all(row["result_count"] == 0 for row in experiment["questions"])

        assert experiment["summary"]["metrics"]["5"]["complete_evidence_rate"] == 0.0


def test_unanswerable_question(arguments, retrieved):
    question = arguments["questions"][-1]
    question.answerability = "unanswerable"

    arguments["mappings"][question.question_id] = {
        "answerability": "unanswerable",
        "evidence_groups": [],
    }

    experiments = run_retrieval_experiments(
        retrieve=Mock(return_value=retrieved),
        configurations=HYBRID_EXPERIMENTS,
        **arguments,
    )

    for experiment in experiments.values():
        assert experiment["summary"]["question_count"] == 6
        assert experiment["summary"]["answerable_count"] == 5
        assert experiment["questions"][-1]["metrics"] == {}


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        ("unknown_id", "unknown chunk"),
        ("duplicate_id", "Duplicate retrieved"),
        ("nonfinite_score", "Nonfinite"),
        ("wrong_ticker", "ticker violates"),
        ("wrong_year", "fiscal year violates"),
        ("too_many_results", "too many"),
    ],
)
def test_invalid_retrieval_results(
    arguments,
    retrieved,
    failure,
    message,
):
    document, score = retrieved[0]

    if failure == "unknown_id":
        document.metadata["_id"] = "unknown"
    elif failure == "duplicate_id":
        retrieved.append((document, score))
    elif failure == "nonfinite_score":
        retrieved[0] = (document, float("nan"))
    elif failure == "wrong_ticker":
        document.metadata["ticker"] = "AAPL"
    elif failure == "wrong_year":
        document.metadata["fiscal_year"] = 2022
    else:
        retrieved *= 6

    with pytest.raises(ValueError, match=message):
        run_retrieval_experiments(
            retrieve=Mock(return_value=retrieved),
            configurations=HYBRID_EXPERIMENTS,
            **arguments,
        )


def test_dense_wrapper(arguments, retrieved):
    store = Mock()
    store.similarity_search_with_score.return_value = retrieved

    experiments = run_dense_experiments(
        store=store,
        **arguments,
    )

    assert list(experiments) == ["E01", "E02"]
    assert store.similarity_search_with_score.call_count == 12


def test_hybrid_wrapper(arguments, retrieved):
    cutoffs = arguments.pop("cutoffs")

    config = {
        "evaluation_cutoffs": cutoffs,
        "result_limit": max(cutoffs),
    }

    with patch(
        "financial_filings_rag.retrieval_evaluation.retrieve_with_score",
        return_value=retrieved,
    ) as retrieve:
        experiments = run_hybrid_experiments(
            client=Mock(),
            dense_embeddings=Mock(),
            sparse_embeddings=Mock(),
            retrieval_config=config,
            **arguments,
        )

    assert len(experiments) == 6
    assert retrieve.call_count == 36

    for call in retrieve.call_args_list:
        assert call.kwargs["k"] == 5
        assert call.kwargs["retrieval_config"] == config


def test_mismatched_evaluation_depth(arguments):
    arguments.pop("cutoffs")

    with pytest.raises(ValueError, match="depth"):
        run_hybrid_experiments(
            client=Mock(),
            dense_embeddings=Mock(),
            sparse_embeddings=Mock(),
            retrieval_config={
                "evaluation_cutoffs": [1, 3, 5],
                "result_limit": 20,
            },
            **arguments,
        )
