# Changelog

## Unreleased

- Added citation metadata and documented how to verify changes to the research.
- Focused the analysis and notebooks on Bitcoin daily returns.
- Documented project maintenance, verification, and reporting.

## Research snapshots

Use releases for reproducible versions of the analysis, not for every small edit. Record the commit, input source and sample dates, exact package versions, verification commands, and regenerated output files. Record the input hash if available, but do not attach raw market data. Distinguish conclusions from benchmark assumptions and descriptive comparisons.

The candidate first snapshot is `v0.1.0`, matching the package version. Before tagging it, rerun the synthetic tests and compare the regenerated summary against [the checked-in results](outputs/tables/v1_master_summary.csv). Do not imply that a snapshot is a peer-reviewed paper or a trading signal.
