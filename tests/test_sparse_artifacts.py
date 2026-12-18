import pytest
from langchain_qdrant import SparseVector

from financial_filings_rag.sparse_artifacts import (
    validate_sparse_vector,
)


def test_valid_sparse_vector():
    vector = SparseVector(
        indices=[100, 200, 300],
        values=[1.0, 1.5, 2.0],
    )

    validate_sparse_vector(vector)


@pytest.mark.parametrize(
    ("indices", "values"),
    [
        ([], []),
        ([100, 200], [1.0]),
        ([100, 100], [1.0, 2.0]),
        ([-1], [1.0]),
        ([2**32], [1.0]),
        ([100], [0.0]),
        ([100], [-1.0]),
        ([100], [float("nan")]),
        ([100], [float("inf")]),
    ],
)
def test_invalid_sparse_vector(indices, values):
    with pytest.raises(ValueError):
        vector = SparseVector(
            indices=indices,
            values=values,
        )

        validate_sparse_vector(vector)
