"""Module 5: Mixed CDF with point-mass atoms at China A-share +/-10% price limits."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..contracts import TestResult


def estimate_limit_atoms(
    df: pd.DataFrame,
    exclude_st: bool = True,
) -> pd.DataFrame:
    """Estimate lower-limit, interior, and upper-limit probabilities overall and by exchange."""
    sub = df[~df["is_st"]].copy() if exclude_st else df.copy()
    if sub.empty:
        raise ValueError("No A-share observations remaining after ST filter.")

    rows = []
    groups = [("ALL", sub)] + [(str(ex), grp) for ex, grp in sub.groupby("exchange")]
    for label, grp in groups:
        n = len(grp)
        n_down = int((grp["limit_state"] == "down").sum())
        n_up = int((grp["limit_state"] == "up").sum())
        n_int = int((grp["limit_state"] == "interior").sum())
        rows.append(
            {
                "group": label,
                "n_obs": n,
                "n_down_limit": n_down,
                "p_down_atom": n_down / n,
                "n_up_limit": n_up,
                "p_up_atom": n_up / n,
                "total_atom_mass": (n_down + n_up) / n,
                "continuous_weight": n_int / n,
            }
        )
    return pd.DataFrame(rows)


def build_mixed_cdf(
    df: pd.DataFrame,
    limit: float = 0.10,
    exclude_st: bool = True,
    alpha: float = 0.05,
    grid_points: int = 401,
) -> tuple[TestResult, pd.DataFrame, pd.DataFrame]:
    """Construct the empirical mixed CDF and compare against a pure continuous Normal baseline."""
    sub = df[~df["is_st"]].copy() if exclude_st else df.copy()
    atom_summary = estimate_limit_atoms(sub, exclude_st=False)
    all_row = atom_summary.loc[atom_summary["group"] == "ALL"].iloc[0]

    p_down = float(all_row["p_down_atom"])
    p_up = float(all_row["p_up_atom"])
    w_cont = float(all_row["continuous_weight"])

    all_rets = np.sort(sub["ret_simple"].to_numpy(dtype=float))
    int_rets = np.sort(sub.loc[sub["limit_state"] == "interior", "ret_simple"].to_numpy(dtype=float))
    n_total = len(all_rets)
    n_int = len(int_rets)

    x_grid = np.linspace(-limit - 0.02, limit + 0.02, grid_points)
    # Empirical full CDF
    emp_cdf = np.searchsorted(all_rets, x_grid, side="right") / n_total
    # Interior continuous ECDF
    f_cont = (np.searchsorted(int_rets, x_grid, side="right") / n_int) if n_int > 0 else np.zeros_like(x_grid)
    # Mixed model: F(x) = p_down * 1[x >= -limit] + p_up * 1[x >= limit] + w_cont * F_cont(x)
    mixed_cdf = p_down * (x_grid >= -limit) + p_up * (x_grid >= limit) + w_cont * f_cont

    # Pure continuous Normal benchmark (misses jump discontinuities at +/-10%)
    mu_hat = float(np.mean(all_rets))
    sd_hat = float(np.std(all_rets, ddof=1))
    normal_cdf = stats.norm.cdf(x_grid, loc=mu_hat, scale=sd_hat)

    cdf_grid = pd.DataFrame(
        {
            "x": x_grid,
            "empirical_cdf": emp_cdf,
            "mixed_cdf": mixed_cdf,
            "continuous_normal_cdf": normal_cdf,
            "abs_err_mixed": np.abs(emp_cdf - mixed_cdf),
            "abs_err_normal": np.abs(emp_cdf - normal_cdf),
        }
    )

    result = TestResult(
        module="M5_Mixed_CDF",
        version="v1",
        asset="China_A_Shares",
        assumption="Daily returns have purely continuous support (no point-mass atoms)",
        method="Mixed CDF decomposition with atoms at +/-10% main-board price limits",
        statistic_name="total_atom_mass",
        statistic=float(p_down + p_up),
        p_value=None,
        alpha=alpha,
        reject_null=None,
        sample_size=n_total,
        notes=(
            f"Descriptive limit-band mass: p_down={p_down:.4%}, p_up={p_up:.4%}, "
            f"max_err_mixed={cdf_grid['abs_err_mixed'].max():.4f}, "
            f"max_err_normal={cdf_grid['abs_err_normal'].max():.4f}"
        ),
    )
    return result, atom_summary, cdf_grid
