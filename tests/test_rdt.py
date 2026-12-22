"""Small synthetic cases, independent SciPy checks and the published snapshot."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from rdt import ProjectConfig, analyze, annual_totals
from rdt.clean_btc import clean_btc_data
from scripts.build_all import run_pipeline

ROOT = Path(__file__).resolve().parents[1]


def sample(percent):
    return pd.DataFrame({"date": pd.date_range("2023-12-29", periods=len(percent)),
                         "ret_simple": np.array(percent) / 100})


class TestSample(unittest.TestCase):
    def setUp(self):
        self.cfg = ProjectConfig(btc_start="2020-01-01", btc_end="2020-01-03")
        self.raw = pd.DataFrame({"time": pd.date_range("2019-12-31", periods=4),
                                 "PriceUSD": [100, 110, 99, 99]})

    def test_first_day_and_zeros(self):
        d, audit = clean_btc_data(self.raw.iloc[::-1], self.cfg)
        np.testing.assert_allclose(d.ret_simple, [.1, -.1, 0])
        self.assertEqual(audit["n_zero_days"], 1)
        self.assertEqual(audit["n_rows"], 3)

    def test_missing_start_interior_or_end(self):
        for i in [0, 2, 3]:
            with self.subTest(i=i), self.assertRaises(ValueError):
                clean_btc_data(self.raw.drop(i), self.cfg)

    def test_duplicate_and_bad_prices(self):
        with self.assertRaises(ValueError):
            clean_btc_data(pd.concat([self.raw, self.raw.iloc[[1]]]), self.cfg)
        for value in [np.inf, -2, 0, np.nan]:
            raw = self.raw.astype({"PriceUSD": float})
            raw.loc[1, "PriceUSD"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                clean_btc_data(raw, self.cfg)


class TestInference(unittest.TestCase):
    def test_against_day_level_scipy(self):
        r = np.array([.3, 2, -7, 8, 0, -2, 3, 0, -1, 1])
        res, s = analyze(annual_totals(sample(r)))
        self.assertEqual(list(res.n), [8, 8, 10])
        self.assertEqual((s["up"], s["down"], s["flat"]), (5, 3, 2))
        self.assertAlmostEqual(res.p_value[0], stats.binomtest(5, 8).pvalue)
        welch = stats.ttest_ind(r[r > 0], -r[r < 0], equal_var=False)
        mean = stats.ttest_1samp(r, 0)
        for i, reference in [(1, welch), (2, mean)]:
            self.assertAlmostEqual(res.statistic[i], reference.statistic)
            self.assertAlmostEqual(res.df[i], reference.df)
            self.assertAlmostEqual(res.p_value[i], reference.pvalue)
            ci = reference.confidence_interval()
            self.assertAlmostEqual(res.ci_low[i], ci.low)
            self.assertAlmostEqual(res.ci_high[i], ci.high)
        self.assertAlmostEqual(s["gain_contribution"] + s["loss_contribution"], r.mean())
        self.assertAlmostEqual(s["sd"], r.std(ddof=1))

    def test_toy_example(self):
        res, _ = analyze(annual_totals(sample([1, 2, -6, 1, -3])))
        self.assertAlmostEqual(res.estimate[0], .6)
        self.assertAlmostEqual(res.estimate[2], -1)

    def test_invalid_or_degenerate(self):
        for values in [[0, 0], [1, -1, -2], [2, 2, -1, -1], [np.nan, 1, -2, 4, -3]]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                analyze(annual_totals(sample(values)))
        with self.assertRaises(ValueError):
            analyze(annual_totals(sample([1, 2, -3, -4])), alpha=0)

    def test_published_results(self):
        folder = ROOT / "outputs" / "tables"
        annual = pd.read_csv(folder / "annual.csv")
        res, steps = analyze(annual)
        self.assertEqual((steps["up"], steps["down"], steps["flat"]), (1518, 1404, 0))
        np.testing.assert_allclose(res.p_value, [.0365599852, .4828361350, .0536335739])
        self.assertEqual(list(res.reject_null), [True, False, False])
        self.assertLess(res.ci_low[2], 0)
        self.assertGreater(res.ci_high[2], 0)
        pd.testing.assert_frame_equal(res, pd.read_csv(folder / "results.csv"), check_exact=False)
        pd.testing.assert_frame_equal(pd.DataFrame([steps]), pd.read_csv(folder / "calculations.csv"),
                                      check_exact=False)


class TestReproduction(unittest.TestCase):
    def test_both_build_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ProjectConfig(Path(tmp), "2020-01-01", "2020-01-06")
            cfg.data_raw.mkdir()
            raw = pd.DataFrame({"time": pd.date_range("2019-12-31", periods=7),
                                "PriceUSD": [100, 105, 103, 95, 95, 101, 102]})
            raw.to_csv(cfg.btc_raw_path, index=False)
            first = run_pipeline(cfg)
            cfg.btc_raw_path.unlink()
            cfg.btc_clean_path.unlink()
            second = run_pipeline(cfg, offline=True)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(len(list(cfg.output_figures.glob("*.png"))), 3)
            for stem in ["annual", "calculations", "results"]:
                for ext in ["tex", "csv"]:
                    self.assertGreater((cfg.output_tables / f"{stem}.{ext}").stat().st_size, 50)

    def test_notebook_examples(self):
        paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual(len(paths), 4)
        for path in paths:
            env = {}
            for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
                if cell["cell_type"] == "code":
                    stream = io.StringIO()
                    with contextlib.redirect_stdout(stream):
                        exec(compile("".join(cell["source"]), path.name, "exec"), env)
                    saved = "".join("".join(out["text"]) for out in cell["outputs"])
                    self.assertEqual(stream.getvalue().split(), saved.split(), path.name)
