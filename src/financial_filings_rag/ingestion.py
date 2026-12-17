"""Discover and collect original SEC annual filings."""

import json
import os
from pathlib import Path

from edgar import Company, set_identity


def collect_filings(
    ticker: str,
    fiscal_years: list[int],
    output_dir: Path,
) -> None:
    """Download annual filings and preserve source metadata."""
    set_identity(os.environ["EDGAR_IDENTITY"])

    company = Company(ticker)
    filings = company.get_filings(
        form="10-K",
        amendments=False,
    )

    records = filings.to_pandas().set_index("accession_number")

    for filing in filings:
        accession = filing.accession_number
        record = records.loc[accession]
        report_date = str(record["reportDate"])[:10]
        fiscal_year = int(report_date[:4])

        if fiscal_year not in fiscal_years:
            continue

        directory = output_dir / accession
        html_path = directory / "filing.html"
        metadata_path = directory / "metadata.json"

        if (
            html_path.is_file()
            and html_path.stat().st_size > 0
            and metadata_path.is_file()
        ):
            print(f"Cached: {ticker} {fiscal_year} | {accession}")
            continue

        html = filing.html()

        if not html or not html.strip():
            raise ValueError(f"Empty filing HTML: {accession}")

        metadata = {
            "ticker": ticker.upper(),
            "company": filing.company,
            "cik": int(filing.cik),
            "form": filing.form,
            "fiscal_year": fiscal_year,
            "report_date": report_date,
            "filing_date": str(filing.filing_date),
            "accession_number": accession,
            "primary_document": record["primaryDocument"],
            "source_url": filing.filing_url,
        }

        directory.mkdir(parents=True, exist_ok=True)
        html_path.write_bytes(html.encode("utf-8"))
        metadata_path.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )

        print(f"Downloaded: {ticker} {fiscal_year} | {accession}")
