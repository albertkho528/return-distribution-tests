"""Module 4: Normal vs. Laplace vs. Cauchy tail and CDF comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..contracts import TestResult


def fit_tail_candidates(returns: pd.Series | np.ndarray) -> dict[str, dict[str, float]]:
    """Fit Normal, Laplace, and Cauchy distributions to daily returns."""
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        raise ValueError("Need at least 10 finite return observations.")

    if np.all(x == x[0]):
        raise ValueError("Need variation in returns to fit a continuous distribution.")
    norm_loc, norm_scale = float(np.mean(x)), float(np.std(x, ddof=1))
    lap_loc, lap_scale = stats.laplace.fit(x)
    cauchy_loc, cauchy_scale = stats.cauchy.fit(x)

    return {
        "normal": {"loc": float(norm_loc), "scale": float(norm_scale)},
        "laplace": {"loc": float(lap_loc), "scale": float(lap_scale)},
        "cauchy": {"loc": float(cauchy_loc), "scale": float(cauchy_scale)},
    }


def compare_cdfs(
    returns: pd.Series | np.ndarray,
    fits: dict[str, dict[str, float]] | None = None,
    alpha: float = 0.05,
) -> tuple[TestResult, pd.DataFrame, pd.DataFrame]:
    """Compare empirical CDF against fitted Normal, Laplace, and Cauchy CDFs."""
    x = np.sort(np.asarray(returns, dtype=float))
    x = x[np.isfinite(x)]
    n = len(x)
    if fits is None:
        fits = fit_tail_candidates(x)

    dist_map = {
        "normal": stats.norm,
        "laplace": stats.laplace,
        "cauchy": stats.cauchy,
    }

    fit_rows = []
    for name, dist in dist_map.items():
        loc = fits[name]["loc"]
        scale = fits[name]["scale"]
        # The two-sided KS distance checks both sides of each empirical CDF jump.
        ks_res = stats.kstest(x, dist.cdf, args=(loc, scale))
        fit_rows.append(
            {
                "distribution": name,
                "loc": loc,
                "scale": scale,
                "sup_cdf_distance": float(ks_res.statistic),
                "ks_statistic": float(ks_res.statistic),
                "ks_p_value_reference": float(ks_res.pvalue),
            }
        )
    fit_table = pd.DataFrame(fit_rows).sort_values("sup_cdf_distance").reset_index(drop=True)

    # Tail quantile comparison
    q_levels = [0.005, 0.01, 0.025, 0.05, 0.50, 0.95, 0.975, 0.99, 0.995]
    q_rows = []
    for q in q_levels:
        row = {"quantile": q, "empirical": float(np.quantile(x, q))}
        for name, dist in dist_map.items():
            row[name] = float(dist.ppf(q, loc=fits[name]["loc"], scale=fits[name]["scale"]))
        q_rows.append(row)
    quantile_table = pd.DataFrame(q_rows)

    normal_row = fit_table.loc[fit_table["distribution"] == "normal"].iloc[0]
    best_dist = str(fit_table.iloc[0]["distribution"])
    excess_kurt = float(stats.kurtosis(x, fisher=True))

    result = TestResult(
        module="M4_Tails_CDF",
        version="v1",
        asset="BTC",
        assumption="Daily returns have thin (Normal) tails",
        method="ECDF vs. Normal, Laplace, and Cauchy CDFs & tail quantiles",
        statistic_name="normal_sup_cdf_dist",
        statistic=float(normal_row["sup_cdf_distance"]),
        p_value=None,
        alpha=alpha,
        reject_null=None,
        sample_size=n,
        notes=f"best_cdf_fit={best_dist}, excess_kurtosis={excess_kurt:.2f}; KS p-values are reference only for fitted CDFs",
    )
    return result, fit_table, quantile_table
