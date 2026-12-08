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
