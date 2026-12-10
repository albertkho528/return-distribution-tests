# Contributing to Return Distribution Tests

Use an issue to propose a change to a hypothesis, sample definition, or inference method before opening a pull request. For a documentation fix or a small bug, go straight to a pull request.

## Verify your change

From a Python 3.10+ virtual environment:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

The tests use synthetic data; leave raw and cleaned market data out of Git. If the analysis changes, run `python scripts/build_all.py` with your own copy of the Coin Metrics CSV and report the before-and-after outputs. If you cannot run it, say which result is still unchecked.

For a research change, record the hypothesis and alternative, sample dates and filters, treatment of zero returns and missing data, test direction and assumptions, and the output tables affected. Separate formal tests from descriptive fit comparisons. Explain changes to numerical results rather than just replacing the output files.

## Reproduce with the locked environment

For the maintained research baseline, use a fresh CPython 3.12 environment on Linux x86-64 (or a matching Linux environment in WSL). The lock pins the SHA-256 of every wheel; it is not a Windows or macOS lock.

```sh
python -m pip install --require-hashes --only-binary=:all: -r requirements.snapshot-py312-linux-x64.lock
python -m pip install --no-build-isolation --no-deps -e .
python -m pip check
python -m unittest discover -s tests -v
```

CI runs this locked install and the synthetic checks. To validate a dependency refresh, also run the full analysis against your local CSV, record its input hash, compare the tables and test decisions with the prior snapshot, and check rendered figures. A byte difference in figures or the last floating-point digits can occur without a change to the analysis. Keep changes to inputs, generated results and inference separate from dependency maintenance.
