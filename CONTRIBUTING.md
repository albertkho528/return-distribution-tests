# Contributing to Return Distribution Tests

Describe the change and its expected behavior in a pull request. For larger changes, discuss the approach in an issue first.

## Verify your change

Create a Python environment, run `python -m pip install -r requirements.txt`, `python -m pip install -e .`, and `python -m unittest discover -s tests -v`.

Record the hypothesis, sample window, filtering, inference method, and changed output for research edits. Use synthetic fixtures in tests. Keep RESSET extracts and restricted data off GitHub.

Include the commands run and any checks that still need a reviewer. Use redacted fixtures in examples and screenshots.
