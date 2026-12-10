# Is a Bitcoin Up Day a Coin Flip?

This project examines Bitcoin's daily USD returns from 2018 to 2025 using Coin Metrics data. It asks whether up and down days are equally likely, how long streaks last, how extreme moves are distributed across months, and how well common distributions describe the returns.

## Start with the notebooks

| Notebook | Question |
| --- | --- |
| [00 · Data preparation](notebooks/00_data_prep.ipynb) | How many daily returns are in the sample? |
| [01 · Binomial](notebooks/01_direction_binomial.ipynb) | Are up and down days equally likely? |
| [02 · Geometric](notebooks/02_memory_geometric.ipynb) | Do up and down streaks behave like geometric random variables? |
| [03 · Poisson](notebooks/03_extremes_poisson.ipynb) | Do monthly counts of extreme days fit a constant-rate Poisson benchmark? |
| [04 · Distribution fit](notebooks/04_tails_cdf.ipynb) | How closely do Normal, Laplace, and Cauchy models match the observed returns? |

Start with notebook 00. In its output, `BTC Clean Audit` gives the sample size (`n_rows`) and the counts of up, down, and zero-return days. The [results tables](outputs/tables/) and [figures](outputs/figures/) are also available on GitHub. Module 04 compares fitted distributions descriptively. Its KS p-values are uncalibrated reference values, and its master-summary p-value and test decision are blank.

## Reproduce locally

1. From the repository root, install the package with `python -m pip install -e .`.
2. Save the Coin Metrics Bitcoin CSV with `time` and `PriceUSD` columns as `data_raw/btc.csv`.
3. Open notebooks 00–04 in Jupyter using the same Python environment, or run `python scripts/build_all.py` to generate the tables and figures together.

Run `python -m unittest discover -s tests -v` to check the pipeline with synthetic data. The tests do not require a market-data download.

For the locked snapshot environment used in CI, see [the contributor guide](CONTRIBUTING.md#reproduce-with-the-locked-environment). The default install above remains available on Windows and other supported environments.

For the headline results, see the [master summary](outputs/tables/v1_master_summary.csv). To cite the project, use the metadata in [`CITATION.cff`](CITATION.cff) and include the exact commit or release tag you used.

[Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md) · [Changelog](CHANGELOG.md) · [Rights and licensing](LICENSE)
