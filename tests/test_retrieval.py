"""Tests for retrieval metadata constraints."""

import pytest
from qdrant_client import models

from financial_filings_rag.retrieval import build_metadata_filter

CONFIG = {"metadata_payload_key": "metadata"}


def test_no_metadata_filter():
    assert build_metadata_filter(CONFIG) is None


def test_ticker_filter():
    result = build_metadata_filter(CONFIG, ticker="aapl")

    assert result.must == [
        models.FieldCondition(
            key="metadata.ticker",
            match=models.MatchValue(value="AAPL"),
        )
    ]


def test_fiscal_year_filter():
    result = build_metadata_filter(
        CONFIG,
        fiscal_years=[2024, 2025],
    )

    assert result.must == [
        models.FieldCondition(
            key="metadata.fiscal_year",
            match=models.MatchAny(any=[2024, 2025]),
        )
    ]


def test_combined_metadata_filter():
    result = build_metadata_filter(
        CONFIG,
        ticker="AAPL",
        fiscal_years=[2025],
    )

    assert len(result.must) == 2
    assert result.must[0].key == "metadata.ticker"
    assert result.must[1].key == "metadata.fiscal_year"


def test_empty_fiscal_year_filter():
    with pytest.raises(ValueError, match="must not be empty"):
        build_metadata_filter(CONFIG, fiscal_years=[])
