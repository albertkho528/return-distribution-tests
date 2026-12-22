# Changelog

## 0.2.0 — Three questions about daily Bitcoin returns

- Retained the exact binomial count test. Added Welch's test of average gain versus absolute loss and the one-sample test of signed returns.
- Replaced the exploratory notebook sequence with four notebooks covering the data and three questions. Each includes executed examples.
- Added an offline calculation from annual moments and a daily build that requires a complete calendar, including the starting price.
- Added checks against day-level SciPy calculations, regression tests for the published figures and tests for the notebook examples.
- The [previous project snapshot](https://github.com/albertkho528/return-distribution-tests/tree/c5eb7627c7cc558f64e2fcfbdb5c50fe26ce908d) preserves the geometric, Poisson and distribution-fit studies. Its [original results](https://github.com/albertkho528/return-distribution-tests/tree/c5eb7627c7cc558f64e2fcfbdb5c50fe26ce908d/outputs/tables) use a different set of hypotheses.

## Earlier verification

- Sample: Bitcoin daily USD returns, 2018-01-01 through 2025-12-31 inclusive. Rebuilt from [Coin Metrics community data](https://github.com/coinmetrics/data/blob/master/csv/btc.csv). The input file available on 2026-12-08 had SHA-256 `06495ff8e643432e6948b7b4686ce44fc106217287dabdc1b38351d9ddec46c3`; the upstream CSV can change independently of this sample.
- Verified with Python 3.12.16, pandas 2.2.3, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and Jinja2 3.1.6. All six synthetic tests passed.
- The full pipeline regenerated the 2,922 observations (1,518 up and 1,404 down) and the same substantive results and test decisions. Several CSVs differed only in trailing floating-point digits. No market-data file was added to Git.
