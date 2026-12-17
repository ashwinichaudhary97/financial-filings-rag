# Parsing Validation

## Configuration

- Parser: SEC2MD 0.1.25
- Input: Original SEC 10-K HTML
- Element extraction: Enabled
- Image embedding: Disabled
- Processed schema version: 1

## Results

| Fiscal year | Pages | Sections | Text elements | Table elements |
|---|---:|---:|---:|---:|
| 2022 | 60 | 22 | 246 | 55 |
| 2023 | 60 | 23 | 235 | 58 |
| 2024 | 59 | 23 | 241 | 55 |
| 2025 | 60 | 23 | 239 | 54 |
| Total | 239 | 91 | 961 | 222 |

- All four filings parsed successfully.
- No empty pages were detected.
- All 1,183 element identifiers were reproducible across repeated parsing.
- No missing or duplicate identifiers were detected within filings.
- All 1,183 element offsets matched their physical page content.
- All 17 sampled FY2025 financial values matched the original filing.
- Processed JSON documents occupied approximately 7.71 MiB.

## Observed Limitations

- Section-specific pages differed from physical pages.
- Physical and printed page numbering differed.
- Minor whitespace inconsistencies remained.
- Relative image references remained in Markdown.
- Financial statement names appeared in multiple contexts.

Both physical and section-specific page structures were preserved.
No custom text normalization was applied.

## Validation Scope

Financial accuracy was assessed through representative spot checks,
not exhaustive table verification. Identifier stability across parser
versions and section-specific transformations was not established.
