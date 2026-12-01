"""Module 1: Exact Binomial test and power analysis for daily return direction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..contracts import TestResult


def _prepare_up_counts(df: pd.DataFrame, zero_policy: str = "drop") -> tuple[int, int, int]:
    n_up = int((df["sign"] > 0).sum())
    n_down = int((df["sign"] < 0).sum())
    n_zero = int((df["sign"] == 0).sum())
    if zero_policy == "drop":
        n_trials = n_up + n_down
        k_success = n_up
    elif zero_policy == "down":
        n_trials = n_up + n_down + n_zero
        k_success = n_up
    elif zero_policy == "split":
        n_trials = n_up + n_down + n_zero
        k_success = n_up + (n_zero // 2)
    else:
        raise ValueError(f"Unsupported zero_policy: {zero_policy!r}")
    if n_trials <= 0:
        raise ValueError("No valid trials after applying zero_policy.")
    return k_success, n_trials, n_zero


def run_exact_binomial(
    df: pd.DataFrame,
    p0: float = 0.5,
    alpha: float = 0.05,
    zero_policy: str = "drop",
) -> tuple[TestResult, pd.DataFrame]:
    """Run a two-sided exact binomial test of H0: P(r_t > 0) = p0."""
    k, n, n_zero = _prepare_up_counts(df, zero_policy=zero_policy)
    res = stats.binomtest(k, n, p=p0, alternative="two-sided")
    ci = res.proportion_ci(confidence_level=1.0 - alpha, method="exact")
    p_hat = k / n

    result = TestResult(
        module="M1_Binomial",
        version="v1",
        asset="BTC",
        assumption="Up and down days are equally likely (p = 0.5)",
        method=f"Two-sided exact binomial test (zero_policy={zero_policy})",
        statistic_name="p_hat",
        statistic=float(p_hat),
        p_value=float(res.pvalue),
        alpha=alpha,
        reject_null=bool(res.pvalue < alpha),
        sample_size=n,
        notes=f"k={k}, n={n}, n_zero={n_zero}, 95% Clopper-Pearson CI=[{ci.low:.4f}, {ci.high:.4f}]",
    )
    summary = pd.DataFrame(
        [
            {
                "zero_policy": zero_policy,
                "k_up": k,
                "n_trials": n,
                "n_zero": n_zero,
                "p_hat": p_hat,
                "ci_low": ci.low,
                "ci_high": ci.high,
                "p_value": res.pvalue,
                "reject_h0": res.pvalue < alpha,
            }
        ]
    )
    return result, summary


def annual_binomial_breakdown(
    df: pd.DataFrame,
    p0: float = 0.5,
    alpha: float = 0.05,
    zero_policy: str = "drop",
) -> pd.DataFrame:
    """Evaluate the exact binomial test separately for each calendar year."""
    rows = []
    for year, grp in df.groupby(df["date"].dt.year):
        k, n, n_zero = _prepare_up_counts(grp, zero_policy=zero_policy)
        res = stats.binomtest(k, n, p=p0, alternative="two-sided")
        rows.append(
            {
                "year": int(year),
                "k_up": k,
                "n_trials": n,
                "n_zero": n_zero,
                "p_hat": k / n,
                "p_value": float(res.pvalue),
                "reject_h0": bool(res.pvalue < alpha),
            }
        )
    return pd.DataFrame(rows)


def compute_power_curve(
    n: int,
    p0: float = 0.5,
    alpha: float = 0.05,
    p_grid: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute exact two-sided binomial power beta(p) across alternative probabilities p."""
    if p_grid is None:
        p_grid = np.linspace(0.40, 0.60, 81)

    ks = np.arange(0, n + 1)
    # Exact rejection region under two-sided exact binomial test at level alpha
    # Vectorized via pmf comparison matching scipy.stats.binomtest two-sided logic
    null_pmf = stats.binom.pmf(ks, n, p0)
    order = np.argsort(null_pmf)
    cum_p = np.cumsum(null_pmf[order])
    reject_mask = np.zeros(n + 1, dtype=bool)
    # Include all k whose exact two-sided p-value <= alpha
    for idx_pos, k_idx in enumerate(order):
        # Sum of all pmfs <= pmf(k_idx)
        p_val = float(null_pmf[null_pmf <= null_pmf[k_idx] + 1e-12].sum())
        if p_val <= alpha:
            reject_mask[k_idx] = True

    reject_ks = ks[reject_mask]
    rows = []
    for p_alt in p_grid:
        power = float(stats.binom.pmf(reject_ks, n, float(p_alt)).sum())
        rows.append({"n": n, "p_alt": float(p_alt), "power": power})
    return pd.DataFrame(rows)
