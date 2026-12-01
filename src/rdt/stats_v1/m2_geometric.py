"""Module 2: Geometric streak distribution and memoryless property tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..contracts import TestResult


def extract_streaks(sign_series: pd.Series, target: int = 1) -> np.ndarray:
    """Extract consecutive run lengths (L >= 1) where sign == target."""
    vals = np.asarray(sign_series, dtype=int)
    streaks: list[int] = []
    run = 0
    for v in vals:
        if v == target:
            run += 1
        elif run > 0:
            streaks.append(run)
            run = 0
    if run > 0:
        streaks.append(run)
    return np.asarray(streaks, dtype=int)


def fit_geometric(streaks: np.ndarray, max_k: int = 10) -> tuple[float, pd.DataFrame]:
    """Fit Geometric(p) on support {1, 2, ...} via MLE p_hat = 1 / mean(L)."""
    if len(streaks) == 0:
        raise ValueError("Streak array is empty.")
    p_hat = float(1.0 / np.mean(streaks))
    rows = []
    n = len(streaks)
    for k in range(1, max_k + 1):
        emp_pmf = float(np.mean(streaks == k))
        theo_pmf = float(stats.geom.pmf(k, p_hat))
        emp_surv = float(np.mean(streaks > k))
        theo_surv = float(stats.geom.sf(k, p_hat))
        rows.append(
            {
                "streak_length_k": k,
                "count": int(np.sum(streaks == k)),
                "emp_pmf": emp_pmf,
                "geom_pmf": theo_pmf,
                "emp_survival": emp_surv,
                "geom_survival": theo_surv,
            }
        )
    return p_hat, pd.DataFrame(rows)


def test_memoryless_property(
    streaks: np.ndarray,
    direction_label: str = "up",
    s_values: tuple[int, ...] = (1, 2, 3),
    t_values: tuple[int, ...] = (1, 2, 3),
    alpha: float = 0.05,
) -> tuple[TestResult, pd.DataFrame]:
    """Evaluate P(L > s + t | L > s) vs. P(L > t) and Geometric(p_hat) survival.

    Uses exact two-sided binomial tests on the conditional exceedance counts against
    the fitted geometric survival probability (1 - p_hat)^t, alongside empirical
    discrepancies.
    """
    p_hat = float(1.0 / np.mean(streaks))
    rows = []
    for s in s_values:
        cond_mask = streaks > s
        n_cond = int(np.sum(cond_mask))
        for t in t_values:
            uncond_surv = float(np.mean(streaks > t))
            theo_surv = float((1.0 - p_hat) ** t)
            if n_cond > 0:
                k_exceed = int(np.sum(streaks > (s + t)))
                cond_surv = k_exceed / n_cond
                pval = float(stats.binomtest(k_exceed, n_cond, p=theo_surv).pvalue)
            else:
                k_exceed = 0
                cond_surv = np.nan
                pval = np.nan
            rows.append(
                {
                    "direction": direction_label,
                    "s": s,
                    "t": t,
                    "n_given_gt_s": n_cond,
                    "k_gt_s_plus_t": k_exceed,
                    "emp_cond_surv": cond_surv,
                    "emp_uncond_surv": uncond_surv,
                    "geom_surv": theo_surv,
                    "abs_diff_vs_uncond": abs(cond_surv - uncond_surv) if n_cond > 0 else np.nan,
                    "binom_p_value": pval,
                }
            )

    table = pd.DataFrame(rows)
    valid = table.dropna(subset=["abs_diff_vs_uncond", "binom_p_value"])
    max_diff = float(valid["abs_diff_vs_uncond"].max()) if not valid.empty else float("nan")
    # Bonferroni-adjusted minimum p-value across tested (s, t) pairs
    m_tests = len(valid)
    min_p_adj = float(min(1.0, valid["binom_p_value"].min() * m_tests)) if m_tests > 0 else None

    result = TestResult(
        module=f"M2_Geometric_{direction_label}",
        version="v1",
        asset="BTC",
        assumption="Past days have no memory (Geometric memoryless property)",
        method="Geometric MLE fit & conditional survival memorylessness check",
        statistic_name="max_abs_surv_diff",
        statistic=max_diff,
        p_value=min_p_adj,
        alpha=alpha,
        reject_null=(min_p_adj < alpha) if min_p_adj is not None else None,
        sample_size=int(len(streaks)),
        notes=f"p_hat={p_hat:.4f}, mean_streak={np.mean(streaks):.3f}, m_pairs={m_tests} (Bonferroni-adjusted min p)",
    )
    return result, table

# Statistical function, not a pytest test case.
test_memoryless_property.__test__ = False
