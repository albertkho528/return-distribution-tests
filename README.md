# Is a Daily Return a Coin Flip? (`return-distribution-tests`)

Testing five foundational assumptions of the coin-flip daily return model on **Bitcoin** (Coin Metrics, 2018–2025) and **China Main-Board A-Shares** (RESSET `DRESSTK`, 2024–2025).

- **v1 (Lecture Note 2 — Random Variables, Distributions, and Moments):** Implemented in `src/rdt/stats_v1/` and orchestrated by `notebooks/00_data_prep.ipynb` through `05_limits_mixed_cdf.ipynb`.
- **v2 (Extended Course Methods):** Reserved in `src/rdt/stats_v2/`, sharing the exact same `data_clean/` schemas, `TestResult` contract, and `viz.py` / `tables.py` exporters.

## Quickstart

1. From the repository root, install the dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
2. Place your raw datasets (excluded from git by `.gitignore`):
   - `data_raw/btc.csv` — Coin Metrics community CSV (`time`, `PriceUSD`).
   - `data_raw/resset/*.csv` — RESSET Daily Merged Stock Data (`DRESSTK`) for Shanghai & Shenzhen main-board A-shares.
3. Run the full pipeline:
   ```bash
   python scripts/build_all.py
   ```
   You can also run the script by absolute path from another directory. The runner reads data and writes results relative to the repository root.
4. To use notebooks or run tests, install the package from the repository root with `python -m pip install -e .` in the same Python environment. Run notebooks `00` through `05` in order, or run the tests (which use synthetic data):
   ```bash
   python -m unittest discover -s tests -v
   ```

Module 4 reports KS distances for the fitted distributions. The table's KS p-values are uncalibrated reference values. Module 5 reports the observed share of returns within the configured tolerance of either price limit. The master summary leaves the p-value and rejection decision blank for these two modules.

## Repository maintenance

[Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md) · [Changelog](CHANGELOG.md) · [Rights and licensing](LICENSE)
