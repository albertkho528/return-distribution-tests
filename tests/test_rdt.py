"""Unit and end-to-end synthetic-data tests for rdt (requires no raw data)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from rdt.clean_ashares import clean_ashares_data
from rdt.clean_btc import clean_btc_data
from rdt.config import ProjectConfig
from rdt.stats_v1 import (
    annual_binomial_breakdown,
    build_mixed_cdf,
    compare_cdfs,
    compute_power_curve,
    count_extreme_arrivals,
    extract_streaks,
    fit_geometric,
    fit_tail_candidates,
    poisson_dispersion_analysis,
    run_exact_binomial,
    test_memoryless_property,
)
from rdt.tables import save_table
from rdt.viz import (
    plot_m1_power_and_proportions,
    plot_m2_streak_survival,
    plot_m3_poisson_arrivals,
    plot_m4_cdf_and_tails,
    plot_m5_mixed_cdf,
)


class TestRdtPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(2026)

    def _make_synthetic_btc(self, n_days: int = 800, drift: float = 0.0) -> pd.DataFrame:
        dates = pd.date_range("2020-01-01", periods=n_days + 1, freq="D")
        rets = self.rng.laplace(loc=drift, scale=0.025, size=n_days)
        prices = 10000.0 * np.concatenate([[1.0], np.cumprod(1.0 + np.clip(rets, -0.5, 0.5))])
        raw = pd.DataFrame({"time": dates.strftime("%Y-%m-%d"), "PriceUSD": prices})
        cfg = ProjectConfig(btc_start="2020-01-01", btc_end="2025-12-31")
        df, _ = clean_btc_data(raw, cfg=cfg)
        return df

    def test_m1_binomial_and_power(self) -> None:
        df_fair = self._make_synthetic_btc(n_days=1000, drift=0.0)
        res, summary = run_exact_binomial(df_fair)
        self.assertEqual(res.module, "M1_Binomial")
        self.assertFalse(summary.empty)
        power_df = compute_power_curve(n=1000)
        p_at_half = power_df.loc[np.isclose(power_df["p_alt"], 0.5), "power"].iloc[0]
        p_at_edge = power_df.loc[np.isclose(power_df["p_alt"], 0.6), "power"].iloc[0]
        self.assertLessEqual(p_at_half, 0.05)
        self.assertGreater(p_at_edge, 0.99)

    def test_m2_geometric_memoryless(self) -> None:
        df = self._make_synthetic_btc(n_days=1200)
        streaks = extract_streaks(df["sign"], target=1)
        p_hat, fit_df = fit_geometric(streaks)
        self.assertTrue(0.2 < p_hat < 0.8)
        res, tbl = test_memoryless_property(streaks, "up")
        self.assertEqual(len(tbl), 9)
        self.assertIsNotNone(res.p_value)

    def test_m3_poisson_dispersion(self) -> None:
        # Overdispersed counts should reject Poisson mean == variance
        dates = pd.date_range("2020-01-31", periods=48, freq=pd.offsets.MonthEnd())
        overdisp = np.array([0, 0, 1, 0, 9, 12, 0, 1] * 6)
        counts_df = pd.DataFrame({"date": dates, "extreme_count": overdisp, "days_in_period": 30})
        res, summary, freq_tbl = poisson_dispersion_analysis(counts_df, cutoff=0.05)
        self.assertTrue(res.reject_null)
        self.assertGreater(res.statistic, 2.0)
        self.assertFalse(freq_tbl.empty)

    def test_m4_tails_laplace_beats_normal(self) -> None:
        x = self.rng.laplace(loc=0.0, scale=0.03, size=2500)
        fits = fit_tail_candidates(x)
        res, fit_tbl, q_tbl = compare_cdfs(x, fits=fits)
        self.assertEqual(fit_tbl.iloc[0]["distribution"], "laplace")
        np.testing.assert_allclose(fit_tbl["sup_cdf_distance"], fit_tbl["ks_statistic"])
        self.assertIsNone(res.p_value)
        self.assertEqual(len(q_tbl), 9)

    def test_m4_plot_without_positive_returns(self) -> None:
        returns = np.linspace(-0.05, -0.01, 50)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ProjectConfig(root_dir=Path(tmp))
            figure = plot_m4_cdf_and_tails(returns, fit_tail_candidates(returns), cfg=cfg)
            self.assertTrue(figure.exists())

    def test_resset_status_and_limit_tolerance(self) -> None:
        raw = pd.DataFrame(
            {
                "Stkcd": ["600000"] * 6,
                "Date": pd.date_range("2024-01-02", periods=6),
                "Dret": [0.05, -0.05, 0.098, 0.16, -0.102, -0.16],
                "Listedstate": ["ST", "*ST", "Norm", "Norm", "Norm", "Norm"],
                "Lstknm": [None, None, "STale name", None, None, None],
            }
        )
        clean, audit = clean_ashares_data(raw)
        self.assertEqual(audit["n_st_rows"], 2)
        self.assertEqual(clean["is_st"].tolist(), [True, True, False, False, False, False])
        self.assertEqual(clean["limit_state"].tolist(), ["up", "down", "up", "interior", "down", "interior"])

    def test_m5_mixed_cdf_atoms(self) -> None:
        n = 2000
        interior = self.rng.normal(0.0, 0.03, size=n)
        clipped = np.clip(interior, -0.10, 0.10)
        # Force explicit 5% up-limit and 4% down-limit atoms
        clipped[:100] = 0.10
        clipped[100:180] = -0.10
        raw = pd.DataFrame(
            {
                "Stkcd": ["600000"] * 1000 + ["000001"] * 1000,
                "Date": pd.date_range("2024-01-02", periods=1000, freq="B").tolist() * 2,
                "Dret": clipped,
                "Lstknm": ["SampleBank"] * n,
                "Trdvol": [100000] * n,
            }
        )
        cfg = ProjectConfig(ashares_start="2024-01-01", ashares_end="2028-12-31")
        clean_df, audit = clean_ashares_data(raw, cfg=cfg)
        self.assertGreater(audit["n_up_limit_rows"], 0)
        res, atoms_tbl, grid_df = build_mixed_cdf(clean_df)
        self.assertIsNone(res.p_value)
        self.assertIsNone(res.reject_null)
        self.assertGreater(res.statistic, 0.05)
        self.assertLess(grid_df["abs_err_mixed"].max(), grid_df["abs_err_normal"].max())

    def test_end_to_end_plots_and_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ProjectConfig(root_dir=Path(tmp))
            btc = self._make_synthetic_btc(n_days=750)
            m1_res, m1_sum = run_exact_binomial(btc)
            m1_ann = annual_binomial_breakdown(btc)
            m1_pow = compute_power_curve(m1_res.sample_size)
            self.assertTrue(plot_m1_power_and_proportions(m1_pow, m1_ann, m1_res.statistic, cfg=cfg).exists())

            up_s = extract_streaks(btc["sign"], 1)
            dn_s = extract_streaks(btc["sign"], -1)
            _, up_fit = fit_geometric(up_s)
            _, dn_fit = fit_geometric(dn_s)
            self.assertTrue(plot_m2_streak_survival(up_fit, dn_fit, cfg=cfg).exists())

            cnt, cut = count_extreme_arrivals(btc, threshold=0.05)
            _, _, freq_tbl = poisson_dispersion_analysis(cnt, cutoff=cut)
            self.assertTrue(plot_m3_poisson_arrivals(cnt, freq_tbl, cfg=cfg).exists())

            fits = fit_tail_candidates(btc["ret_simple"])
            self.assertTrue(plot_m4_cdf_and_tails(btc["ret_simple"], fits, cfg=cfg).exists())

            ashares = pd.DataFrame(
                {
                    "stkcd": ["600000"] * 200,
                    "exchange": ["SSE"] * 200,
                    "date": pd.date_range("2024-01-02", periods=200, freq="B"),
                    "ret_simple": np.clip(self.rng.normal(0, 0.04, 200), -0.10, 0.10),
                    "is_st": [False] * 200,
                    "limit_pct": [0.10] * 200,
                    "limit_state": ["interior"] * 180 + ["up"] * 10 + ["down"] * 10,
                }
            )
            _, _, grid = build_mixed_cdf(ashares)
            self.assertTrue(plot_m5_mixed_cdf(grid, cfg=cfg).exists())

            csv_p, tex_p = save_table(m1_sum, "v1_m01_test", caption="Test", label="tab:test", cfg=cfg)
            self.assertTrue(csv_p.exists() and tex_p.exists())
            latex = tex_p.read_text(encoding="utf-8")
            self.assertTrue(latex.startswith(r"\begin{table}"))
            self.assertIn(r"\resizebox{\linewidth}", latex)


if __name__ == "__main__":
    unittest.main()
