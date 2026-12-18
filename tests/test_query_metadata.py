"""Regression tests for query-derived metadata constraints."""

import pytest
from langchain_core.documents import Document

from financial_filings_rag.query_metadata import (
    build_company_catalog,
    extract_query_metadata,
)


@pytest.fixture
def catalog():
    documents = [
        Document(
            page_content="Example financial disclosure",
            metadata={
                "ticker": "EXM",
                "company": "Example Inc.",
                "fiscal_year": year,
            },
        )
        for year in (2022, 2023, 2024, 2025)
    ]

    return build_company_catalog(documents)


def test_company_name_and_comparative_years(catalog):
    result = extract_query_metadata(
        "What was Example's revenue in FY2023?",
        catalog,
    )

    assert result["ticker"] == "EXM"
    assert result["requested_years"] == [2023]
    assert result["fiscal_years"] == [2023, 2024, 2025]


def test_multiple_requested_years(catalog):
    result = extract_query_metadata(
        "Compare EXM income in FY2022 and FY2024.",
        catalog,
    )

    assert result["requested_years"] == [2022, 2024]
    assert result["fiscal_years"] == [2022, 2023, 2024, 2025]


def test_latest_fiscal_year(catalog):
    result = extract_query_metadata(
        "What was EXM revenue in fiscal year 2025?",
        catalog,
    )

    assert result["fiscal_years"] == [2025]


def test_missing_constraints(catalog):
    result = extract_query_metadata(
        "What was total revenue?",
        catalog,
    )

    assert result["ticker"] is None
    assert result["requested_years"] == []
    assert result["fiscal_years"] is None


def test_unavailable_year_falls_back(catalog):
    result = extract_query_metadata(
        "What was EXM revenue in FY2026?",
        catalog,
    )

    assert result["requested_years"] == [2026]
    assert result["fiscal_years"] is None
