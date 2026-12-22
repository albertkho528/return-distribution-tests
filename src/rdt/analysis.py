"""Reproduce all three two-sided tests from annual counts and moments."""

from math import sqrt

import numpy as np
import pandas as pd
from scipy import stats


def annual_totals(daily: pd.DataFrame) -> pd.DataFrame:
    """Return sizes are measured in percentage points. Loss sizes are positive."""
    r = 100 * daily["ret_simple"]
    if r.empty or not np.isfinite(r).all():
        raise ValueError("Expected finite daily returns.")
    gains, losses = r.clip(lower=0), (-r).clip(lower=0)
    return pd.DataFrame({
        "year": daily.date.dt.year,
        "up": (r > 0).astype(int), "down": (r < 0).astype(int), "flat": (r == 0).astype(int),
        "gain_sum": gains, "loss_sum": losses,
        "gain_sq": gains**2, "loss_sq": losses**2,
    }).groupby("year", as_index=False).sum()


def _variance(n, total, squares):
    return (squares - total**2 / n) / (n - 1)


def analyze(annual: pd.DataFrame, alpha=0.05):
    """Return a short results table and the numerical steps behind each test."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie between zero and one.")
    counts = annual[["up", "down", "flat"]]
    moments = annual[["gain_sum", "loss_sum", "gain_sq", "loss_sq"]]
    for frame in (counts, moments):
        if not np.isfinite(frame).all().all() or (frame < 0).any().any():
            raise ValueError("Expected finite, nonnegative totals.")
    if (counts % 1 != 0).any().any():
        raise ValueError("Day counts must be integers.")
    up, down, flat = map(int, counts.sum())
    if min(up, down) < 2:
        raise ValueError("Welch's test needs at least two gains and two losses.")
    g, loss_total, g2, loss_sq = map(float, moments.sum())
    changed = up + down
    n = changed + flat

    # 1. Conditional on a nonzero return.
    sign = stats.binomtest(up, changed, p=0.5, alternative="two-sided")
    sign_ci = sign.proportion_ci(confidence_level=1-alpha, method="exact")

    # 2. Compare positive magnitudes. Both means contribute to the standard error.
    gain, loss = g / up, loss_total / down
    vg, vl = _variance(up, g, g2), _variance(down, loss_total, loss_sq)
    if min(vg, vl) < -1e-10:
        raise ValueError("Inconsistent sums of squared returns.")
    a, b = max(0, vg) / up, max(0, vl) / down
    if a + b <= 0:
        raise ValueError("Welch's test requires a positive standard error.")
    se_gap = sqrt(a + b)
    df_gap = (a + b)**2 / (a**2 / (up - 1) + b**2 / (down - 1))

    # 3. Retain zero days in the unconditional mean and use signed returns.
    mean = (g - loss_total) / n
    sd = sqrt(_variance(n, g - loss_total, g2 + loss_sq))
    se_mean = sd / sqrt(n)

    def t_result(name, sample_size, estimate, se, df, unit):
        t = estimate / se
        p = 2 * stats.t.sf(abs(t), df)
        margin = stats.t.isf(alpha / 2, df) * se
        return [name, sample_size, estimate, unit, 0, t, df, p,
                estimate - margin, estimate + margin]

    rows = [
        ["Exact binomial", changed, up / changed, "fraction", 0.5, up, None,
         sign.pvalue, sign_ci.low, sign_ci.high],
        t_result("Welch", changed, gain - loss, se_gap, df_gap, "percentage points"),
        t_result("One-sample t", n, mean, se_mean, n - 1, "percent"),
    ]
    results = pd.DataFrame(rows, columns=[
        "test", "n", "estimate", "unit", "null", "statistic", "df", "p_value",
        "ci_low", "ci_high",
    ])
    results["alpha"] = alpha
    results["reject_null"] = results.p_value < alpha
    steps = dict(up=up, down=down, flat=flat, expected=changed/2,
                 gain=gain, loss=loss, gain_variance=vg, loss_variance=vl,
                 se_gap=se_gap, gain_contribution=g/n, loss_contribution=-loss_total/n,
                 sd=sd, se_mean=se_mean)
    return results, steps
