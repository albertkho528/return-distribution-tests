# Is a Daily Return a Coin Flip?

Bitcoin rose on **1,518 of 2,922 days** from January 2018 through December 2025. That was 57 more rises than a fair coin would predict. The average daily return was positive, but its 95% confidence interval just included zero.

A day with a 6% loss counts as one down day. It can also wipe out several smaller gains. The three questions below separate how often the price rose from how far it moved.

## Results

| Question | Sample estimate | Two-sided test | p-value | Decision at 5% |
| --- | ---: | --- | ---: | --- |
| [Was the up-day probability 50%?](notebooks/01_direction_binomial.ipynb) | 51.95% | Exact binomial | 3.66% | Reject 50% |
| [Were the average gain and loss equal in size?](notebooks/02_gain_loss_welch.ipynb) | +0.0663 percentage points | Welch's two-sample t | 48.28% | Fail to reject equality |
| [Was the mean daily return zero?](notebooks/03_mean_return.ipynb) | +0.1221% | One-sample t | 5.36% | Fail to reject zero |

![The exact binomial distribution with both tails shaded beyond a distance of 57 up days](outputs/figures/01_binomial.png)

The fair-coin benchmark gives an expected count of 1,461. Both tails count toward the p-value, including outcomes outside the range shown. The second and third tests use the same returns in different ways.

| [Gain and loss sizes](outputs/figures/02_sizes.png) | [Mean daily return](outputs/figures/03_mean.png) |
| --- | --- |
| ![Average gain of 2.3141% and average loss size of 2.2479%](outputs/figures/02_sizes.png) | ![The 95% confidence interval runs from −0.0019% to +0.2462%](outputs/figures/03_mean.png) |

The average gain was **2.3141%** and the average loss size was **2.2479%**. Weighting each by its share of days gives **1.2022% − 1.0801% = 0.1221%** per day. This is an arithmetic average. Compounded growth is a separate quantity.

[Annual totals](outputs/tables/annual.csv) · [Calculation details](outputs/tables/calculations.csv) · [Tests and intervals](outputs/tables/results.csv)

## Reproduce the results

Use Python 3.10 or newer. From the repository root, install the package once. The offline build uses the eight annual rows committed with the project. It needs no price download.

```sh
python -m pip install -e .
python scripts/build_all.py --offline
python -m unittest discover -s tests -v
```

Start with [00 · From prices to returns](notebooks/00_data_prep.ipynb), then follow the linked questions above. Each notebook runs independently with the installed package. GitHub displays the saved calculations without a local Python installation.

### Rebuild from daily prices

Download [Coin Metrics Community Data for BTC](https://github.com/coinmetrics/data/blob/master/csv/btc.csv) and save the CSV as `data_raw/btc.csv`. The full build reads `time` and `PriceUSD`, checks the calendar and regenerates the annual totals, tables and figures.

```sh
python scripts/build_all.py
```

Use `python scripts/build_all.py --input path/to/btc.csv` for another file location. Both build modes write to `outputs/`. The full build also writes the local daily series to `data_clean/btc_daily.csv`. Raw prices and daily returns stay out of Git.

- **Sample.** December 31, 2017 supplies the starting price. The next 2,922 calendar days include weekends and leap days. Missing dates, duplicate dates and invalid prices stop the full build.
- **Units.** The daily series stores simple returns as fractions. Annual sums use daily percentage moves, with positive loss magnitudes. The squared sums let the offline build recover the sample variances. The direction test reports a fraction, the size difference uses percentage points, and the signed mean uses percent.
- **Zeros.** The sample contained no unchanged days. The first two tests exclude flat days. The signed mean includes them.
- **Inference.** Each test uses a separate 5% threshold without a multiple-testing adjustment. The binomial model assumes independent signs with a common probability. The t-tests use large-sample approximations and assume independent observations under stable conditions. The analysis does not verify those assumptions or predict future returns.

For the step-by-step calculations see [analysis.py](src/rdt/analysis.py). For the locked environment and checks see [CONTRIBUTING.md](CONTRIBUTING.md). Cite the exact revision with [CITATION.cff](CITATION.cff).

## Earlier study

The [previous version](https://github.com/albertkho528/return-distribution-tests/tree/c5eb7627c7cc558f64e2fcfbdb5c50fe26ce908d) contains the exploratory work on streaks, monthly extremes and fitted distributions. Its notebooks, code, figures and tables remain available together at that revision.

[Changelog](CHANGELOG.md) · [Security](SECURITY.md) · [Rights and licensing](LICENSE)
