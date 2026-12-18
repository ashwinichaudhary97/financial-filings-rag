"""Extract explicit company and fiscal-year constraints from queries."""

import re

from langchain_core.documents import Document


def build_company_catalog(documents: list[Document]) -> dict:
    """Derive company names and available filing years from the corpus."""
    catalog = {}

    for document in documents:
        metadata = document.metadata
        ticker = metadata["ticker"]

        entry = catalog.setdefault(
            ticker,
            {
                "names": set(),
                "fiscal_years": set(),
            },
        )

        company = metadata["company"]

        short_name = re.sub(
            r"\s+(?:Inc\.?|Corporation|Corp\.?|Ltd\.?|PLC)$",
            "",
            company,
            flags=re.IGNORECASE,
        )

        entry["names"].update({ticker, company, short_name})
        entry["fiscal_years"].add(metadata["fiscal_year"])

    return catalog


def extract_query_metadata(question: str, catalog: dict) -> dict:
    """Extract conservative constraints using only query text."""
    tickers = []

    for ticker, entry in catalog.items():
        if any(
            re.search(
                rf"(?<!\w){re.escape(name)}(?!\w)",
                question,
                flags=re.IGNORECASE,
            )
            for name in entry["names"]
        ):
            tickers.append(ticker)

    requested_years = sorted(
        {
            int(year)
            for year in re.findall(
                r"\b(?:FY\s*|fiscal\s+year\s+)(20\d{2})\b",
                question,
                flags=re.IGNORECASE,
            )
        }
    )

    ticker = tickers[0] if len(tickers) == 1 else None

    available_years = (
        catalog[ticker]["fiscal_years"]
        if ticker is not None
        else {year for entry in catalog.values() for year in entry["fiscal_years"]}
    )

    filing_years = sorted(
        year
        for year in available_years
        if requested_years and year >= min(requested_years)
    )

    return {
        "ticker": ticker,
        "requested_years": requested_years,
        "fiscal_years": filing_years or None,
    }
