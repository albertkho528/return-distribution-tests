# Contributing

Use an issue to propose a change to a hypothesis, sample definition or inference method. For a documentation fix or a small bug, go straight to a pull request.

## Verify a change

Use a Python 3.10+ virtual environment at the repository root.

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
python scripts/build_all.py --offline
```

The tests use synthetic price histories and committed annual aggregates. They check the three published results, compare the formulas with SciPy on individual returns, exercise both build modes and run the code cells in each notebook. Each notebook must work independently from the repository root. Keep its saved output current.

The offline path checks inference from counts, sums and sums of squares. To verify the input prices and calendar as well, place the Coin Metrics CSV at `data_raw/btc.csv` and run `python scripts/build_all.py`. Check all three figures, compare the tables and record the sample, input source and numerical changes. Keep raw prices and daily data out of Git.

The printable tables in `outputs/tables` use the LaTeX packages `booktabs` and `graphicx`. The CSV versions retain the numerical details and full precision.

## Reproduce with the locked environment

For the maintained research baseline, use a fresh CPython 3.12 environment on Linux x86-64 (or a matching Linux environment in WSL). The lock pins the SHA-256 of every wheel; it is not a Windows or macOS lock.

```sh
python -m pip install --require-hashes --only-binary=:all: -r requirements.snapshot-py312-linux-x64.lock
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
python -m unittest discover -s tests -v
```

CI runs this locked install and the full test suite. To validate a dependency refresh, also run the full analysis against your local CSV, record its input hash, compare the tables and test decisions with the prior snapshot, and check rendered figures. A byte difference in figures or the last floating-point digits can occur without a change to the analysis. Keep changes to inputs, generated results and inference separate from dependency maintenance.
