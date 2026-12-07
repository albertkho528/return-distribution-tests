"""Unit and end-to-end synthetic-data tests for rdt (requires no raw data)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from rdt.clean_btc import clean_btc_data
from rdt.config import ProjectConfig
from rdt.stats_v1 import (
    compare_cdfs,
    compute_power_curve,
    extract_streaks,
    fit_geometric,
    fit_tail_candidates,
    poisson_dispersion_analysis,
    run_exact_binomial,
    test_memoryless_property,
)
from rdt.viz import plot_m4_cdf_and_tails
from scripts.build_all import run_pipeline


class TestRdtPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.rng = np.random.default_rng(2026)

    def _make_synthetic_prices(self, n_days: int, drift: float) -> pd.DataFrame:
        dates = pd.date_range("2020-01-01", periods=n_days + 1, freq="D")
        rets = self.rng.laplace(loc=drift, scale=0.025, size=n_days)
        prices = 10000.0 * np.concatenate([[1.0], np.cumprod(1.0 + np.clip(rets, -0.5, 0.5))])
        return pd.DataFrame({"time": dates.strftime("%Y-%m-%d"), "PriceUSD": prices})

    def _make_synthetic_btc(self, n_days: int = 800, drift: float = 0.0) -> pd.DataFrame:
        raw = self._make_synthetic_prices(n_days, drift)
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

    def test_end_to_end_bitcoin_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = ProjectConfig(root_dir=Path(tmp))
            cfg.btc_raw_path.parent.mkdir()
            self._make_synthetic_prices(750, drift=0.0).to_csv(cfg.btc_raw_path, index=False)

            summary = run_pipeline(cfg)

            self.assertEqual(summary["asset"].tolist(), ["BTC"] * 5)
            self.assertEqual(
                summary["module"].tolist(),
                ["M1_Binomial", "M2_Geometric_up", "M2_Geometric_down", "M3_Poisson", "M4_Tails_CDF"],
            )
            self.assertTrue(cfg.btc_clean_path.exists())
            self.assertEqual(
                {p.name for p in cfg.output_figures.glob("*.png")},
                {
                    "v1_m01_binomial_power.png",
                    "v1_m02_streak_survival.png",
                    "v1_m03_poisson_arrivals.png",
                    "v1_m04_cdf_tails.png",
                },
            )
            csv_path = cfg.output_tables / "v1_master_summary.csv"
            self.assertEqual(pd.read_csv(csv_path)["module"].tolist(), summary["module"].tolist())
            latex = (cfg.output_tables / "v1_master_summary.tex").read_text(encoding="utf-8")
            self.assertTrue(latex.startswith(r"\begin{table}"))
            self.assertIn(r"\resizebox{\linewidth}", latex)


if __name__ == "__main__":
    unittest.main()
