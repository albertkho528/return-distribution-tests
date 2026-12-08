# Changelog

## Unreleased

- Added citation metadata and documented how to verify changes to the research.
- Focused the analysis and notebooks on Bitcoin daily returns.
- Documented project maintenance, verification, and reporting.

## Research snapshots

Use releases for reproducible versions of the analysis, not for every small edit. Record the commit, input source and sample dates, exact package versions, verification commands, and regenerated output files. Record the input hash if available, but do not attach raw market data. Distinguish conclusions from benchmark assumptions and descriptive comparisons.

The candidate first snapshot is `v0.1.0`, matching the package version. Before tagging it, rerun the synthetic tests and compare the regenerated summary against [the checked-in results](outputs/tables/v1_master_summary.csv). Do not imply that a snapshot is a peer-reviewed paper or a trading signal.

### Candidate v0.1.0 verification

- Sample: Bitcoin daily USD returns, 2018-01-01 through 2025-12-31 inclusive. Rebuilt from [Coin Metrics community data](https://github.com/coinmetrics/data/blob/master/csv/btc.csv). The input file available on 2026-12-08 had SHA-256 `06495ff8e643432e6948b7b4686ce44fc106217287dabdc1b38351d9ddec46c3`; the upstream CSV can change independently of this sample.
- Verified with Python 3.12.16, pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and Jinja2 3.1.6. All six synthetic tests passed.
- The full pipeline regenerated the 2,922 observations (1,518 up and 1,404 down) and the same substantive results and test decisions. Several CSVs differed only in trailing floating-point digits. No market-data file was added to Git.
