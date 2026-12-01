"""Module 3: Poisson arrival test and mean-variance equality for extreme return days."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..contracts import TestResult


def count_extreme_arrivals(
    df: pd.DataFrame,
    threshold: float = 0.05,
    freq: str = "ME",
    use_sigma: bool = False,
    sigma_k: float = 2.0,
) -> tuple[pd.DataFrame, float]:
    """Count extreme days (|r_t| > cutoff) per fixed calendar period."""
    if use_sigma:
        cutoff = float(sigma_k * df["ret_simple"].std(ddof=1))
    else:
        cutoff = float(threshold)

    tmp = df[["date", "abs_ret"]].copy()
    tmp["is_extreme"] = (tmp["abs_ret"] > cutoff).astype(int)
    grouped = (
        tmp.set_index("date")["is_extreme"]
        .resample(pd.offsets.MonthEnd() if freq == "ME" else freq)
        .agg(["sum", "count"])
        .rename(columns={"sum": "extreme_count", "count": "days_in_period"})
        .reset_index()
    )
    grouped = grouped[grouped["days_in_period"] > 0].reset_index(drop=True)
    return grouped, cutoff


def poisson_dispersion_analysis(
    counts_df: pd.DataFrame,
    cutoff: float,
    alpha: float = 0.05,
) -> tuple[TestResult, pd.DataFrame, pd.DataFrame]:
    """Test Poisson mean == variance via Fisher's index of dispersion and exact PMF comparison."""
    counts = counts_df["extreme_count"].to_numpy(dtype=float)
    m = len(counts)
    if m < 2:
        raise ValueError("Need at least 2 time periods for Poisson dispersion test.")

    lam_hat = float(np.mean(counts))
    sample_var = float(np.var(counts, ddof=1))
    dispersion_ratio = float(sample_var / lam_hat) if lam_hat > 0 else float("nan")

    # Under H0: counts ~ i.i.d. Poisson(lambda), T = (m - 1) * s^2 / lam_hat ~ chi2(m - 1)
    chi2_stat = float((m - 1) * dispersion_ratio) if lam_hat > 0 else float("nan")
    if np.isnan(chi2_stat):
        p_val = None
    else:
        p_upper = float(stats.chi2.sf(chi2_stat, df=m - 1))
        p_lower = float(stats.chi2.cdf(chi2_stat, df=m - 1))
        p_val = float(min(1.0, 2.0 * min(p_upper, p_lower)))

    max_k = int(max(counts.max(), np.ceil(lam_hat + 3 * np.sqrt(max(lam_hat, 1.0)))))
    freq_rows = []
    for k in range(0, max_k + 1):
        obs = int(np.sum(counts == k))
        exp = float(m * stats.poisson.pmf(k, lam_hat))
        freq_rows.append(
            {
                "k_extremes": k,
                "observed_periods": obs,
                "observed_prop": obs / m,
                "poisson_prob": float(stats.poisson.pmf(k, lam_hat)),
                "expected_periods": exp,
            }
        )
    freq_table = pd.DataFrame(freq_rows)

    summary_table = pd.DataFrame(
        [
            {
                "cutoff_abs_ret": cutoff,
                "n_periods": m,
                "total_extremes": int(counts.sum()),
                "mean_lambda_hat": lam_hat,
                "sample_variance": sample_var,
                "dispersion_index_var_over_mean": dispersion_ratio,
                "chi2_dispersion_stat": chi2_stat,
                "df": m - 1,
                "two_sided_p_value": p_val,
                "reject_h0": (p_val < alpha) if p_val is not None else None,
            }
        ]
    )

    result = TestResult(
        module="M3_Poisson",
        version="v1",
        asset="BTC",
        assumption="Extreme days arrive at a constant Poisson rate (mean = variance)",
        method="Poisson dispersion index test (mean vs. variance) & exact PMF comparison",
        statistic_name="var_to_mean_ratio",
        statistic=dispersion_ratio,
        p_value=p_val,
        alpha=alpha,
        reject_null=(p_val < alpha) if p_val is not None else None,
        sample_size=m,
        notes=f"cutoff={cutoff:.4f}, lambda_hat={lam_hat:.3f}, var={sample_var:.3f}, chi2={chi2_stat:.2f}",
    )
    return result, summary_table, freq_table
