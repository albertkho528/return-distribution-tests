"""Shared Matplotlib styling and figure generators for Modules 1-5."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import DEFAULT_CONFIG, ProjectConfig

PALETTE = {
    "cobalt": "#0F4C81",
    "teal": "#0F766E",
    "amber": "#B45309",
    "crimson": "#991B1B",
    "slate": "#4B5563",
    "ink": "#111827",
    "grid": "#E5E7EB",
}


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.edgecolor": PALETTE["slate"],
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def save_figure(fig: plt.Figure, filename: str, cfg: ProjectConfig = DEFAULT_CONFIG) -> Path:
    cfg.output_figures.mkdir(parents=True, exist_ok=True)
    out = cfg.output_figures / filename
    fig.savefig(out)
    plt.close(fig)
    return out


def plot_m1_power_and_proportions(
    power_df: pd.DataFrame,
    annual_df: pd.DataFrame,
    p_hat_full: float,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    prefix: str = "v1",
) -> Path:
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

    ax1.plot(power_df["p_alt"], power_df["power"], color=PALETTE["cobalt"], lw=2.0)
    ax1.axvline(0.5, color=PALETTE["slate"], ls="--", lw=1.0, label="Null p = 0.50")
    ax1.axvline(p_hat_full, color=PALETTE["crimson"], ls=":", lw=1.5, label=f"Observed p_hat = {p_hat_full:.3f}")
    ax1.axhline(0.80, color=PALETTE["teal"], ls="-.", lw=1.0, label="80% Power")
    ax1.set_title("Exact Two-Sided Binomial Power Curve")
    ax1.set_xlabel("Alternative Up-Day Probability (p)")
    ax1.set_ylabel("Power")
    ax1.set_ylim(0, 1.03)
    ax1.legend(loc="lower right")

    ax2.bar(annual_df["year"].astype(str), annual_df["p_hat"], color=PALETTE["cobalt"], alpha=0.85)
    ax2.axhline(0.5, color=PALETTE["crimson"], ls="--", lw=1.2, label="Coin-flip p = 0.50")
    ax2.set_title("Annual Up-Day Proportion (BTC)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Up-Day Proportion")
    ax2.set_ylim(0.35, 0.65)
    ax2.tick_params(axis="x", rotation=45)
    ax2.legend()

    fig.tight_layout()
    return save_figure(fig, f"{prefix}_m01_binomial_power.png", cfg=cfg)


def plot_m2_streak_survival(
    up_fit_df: pd.DataFrame,
    down_fit_df: pd.DataFrame,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    prefix: str = "v1",
) -> Path:
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)

    for ax, df, title, col in [
        (ax1, up_fit_df, "Up-Day Streak Survival", PALETTE["cobalt"]),
        (ax2, down_fit_df, "Down-Day Streak Survival", PALETTE["teal"]),
    ]:
        ax.plot(df["streak_length_k"], df["emp_survival"], "o-", color=col, lw=1.8, label="Empirical P(L > k)")
        ax.plot(df["streak_length_k"], df["geom_survival"], "--", color=PALETTE["crimson"], lw=1.6, label="Geometric Fit")
        ax.set_title(title)
        ax.set_xlabel("Streak Length k (days)")
        ax.set_yscale("log")
        ax.legend()
    ax1.set_ylabel("Survival Probability P(L > k) [log scale]")

    fig.tight_layout()
    return save_figure(fig, f"{prefix}_m02_streak_survival.png", cfg=cfg)


def plot_m3_poisson_arrivals(
    counts_df: pd.DataFrame,
    freq_df: pd.DataFrame,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    prefix: str = "v1",
) -> Path:
    apply_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

    ax1.bar(counts_df["date"], counts_df["extreme_count"], width=22, color=PALETTE["cobalt"], alpha=0.85)
    ax1.axhline(counts_df["extreme_count"].mean(), color=PALETTE["crimson"], ls="--", lw=1.3, label="Mean rate")
    ax1.set_title("Extreme Return Days per Period (BTC)")
    ax1.set_xlabel("Period")
    ax1.set_ylabel("Extreme Days Count")
    ax1.legend()

    x = freq_df["k_extremes"]
    ax2.bar(x - 0.18, freq_df["observed_prop"], width=0.36, color=PALETTE["cobalt"], label="Observed")
    ax2.bar(x + 0.18, freq_df["poisson_prob"], width=0.36, color=PALETTE["amber"], alpha=0.85, label="Poisson Fit")
    ax2.set_title("Empirical vs. Exact Poisson Count Distribution")
    ax2.set_xlabel("Extreme Days per Period (k)")
    ax2.set_ylabel("Probability")
    ax2.legend()

    fig.tight_layout()
    return save_figure(fig, f"{prefix}_m03_poisson_arrivals.png", cfg=cfg)


def plot_m4_cdf_and_tails(
    returns: pd.Series | np.ndarray,
    fits: dict[str, dict[str, float]],
    cfg: ProjectConfig = DEFAULT_CONFIG,
    prefix: str = "v1",
) -> Path:
    apply_style()
    x = np.sort(np.asarray(returns, dtype=float))
    x = x[np.isfinite(x)]
    ecdf = np.arange(1, len(x) + 1) / len(x)
    lo, hi = np.quantile(x, [0.005, 0.995])
    grid = np.linspace(lo, hi, 400)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.step(x, ecdf, where="post", color=PALETTE["ink"], lw=2.0, label="Empirical CDF")
    ax1.plot(grid, stats.norm.cdf(grid, **fits["normal"]), "--", color=PALETTE["crimson"], lw=1.5, label="Normal")
    ax1.plot(grid, stats.laplace.cdf(grid, **fits["laplace"]), "-.", color=PALETTE["cobalt"], lw=1.6, label="Laplace")
    ax1.plot(grid, stats.cauchy.cdf(grid, **fits["cauchy"]), ":", color=PALETTE["teal"], lw=1.8, label="Cauchy")
    ax1.set_xlim(lo, hi)
    ax1.set_title("Empirical vs. Candidate CDFs (BTC)")
    ax1.set_xlabel("Daily Simple Return")
    ax1.set_ylabel("CDF F(r)")
    ax1.legend()

    # Right-tail survival on log scale
    pos = x[x > 0]
    if len(pos):
        xmax = float(np.quantile(pos, 0.995))
        tail_x = np.unique(np.r_[0.0, pos])
        surv = (len(x) - np.searchsorted(x, tail_x, side="right")) / len(x)
        pgrid = np.linspace(0.0, xmax, 250)
        ax2.step(tail_x, np.where(surv > 0, surv, np.nan), where="post", color=PALETTE["ink"], lw=2.0, label="Empirical Tail")
        ax2.plot(pgrid, stats.norm.sf(pgrid, **fits["normal"]), "--", color=PALETTE["crimson"], lw=1.5, label="Normal")
        ax2.plot(pgrid, stats.laplace.sf(pgrid, **fits["laplace"]), "-.", color=PALETTE["cobalt"], lw=1.6, label="Laplace")
        ax2.plot(pgrid, stats.cauchy.sf(pgrid, **fits["cauchy"]), ":", color=PALETTE["teal"], lw=1.8, label="Cauchy")
        ax2.set_xlim(0, xmax)
        ax2.legend()
    else:
        ax2.text(0.5, 0.5, "No positive returns in the sample", transform=ax2.transAxes, ha="center")
    ax2.set_yscale("log")
    ax2.set_ylim(1e-3, 1.0)
    ax2.set_title("Upper-Tail Survival Function (Log Scale)")
    ax2.set_xlabel("Positive Daily Return (r > 0)")
    ax2.set_ylabel("P(R > r)")

    fig.tight_layout()
    return save_figure(fig, f"{prefix}_m04_cdf_tails.png", cfg=cfg)


def plot_m5_mixed_cdf(
    cdf_grid: pd.DataFrame,
    limit: float = 0.10,
    cfg: ProjectConfig = DEFAULT_CONFIG,
    prefix: str = "v1",
) -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot(cdf_grid["x"], cdf_grid["empirical_cdf"], color=PALETTE["ink"], lw=2.2, label="Empirical CDF")
    ax.plot(cdf_grid["x"], cdf_grid["mixed_cdf"], "--", color=PALETTE["cobalt"], lw=1.8, label="Mixed CDF (with +/-10% atoms)")
    ax.plot(cdf_grid["x"], cdf_grid["continuous_normal_cdf"], ":", color=PALETTE["crimson"], lw=1.8, label="Continuous Normal Baseline")
    ax.axvline(-limit, color=PALETTE["teal"], ls="-.", lw=1.0, alpha=0.8, label="Price Limits (+/-10%)")
    ax.axvline(limit, color=PALETTE["teal"], ls="-.", lw=1.0, alpha=0.8)
    ax.set_title("China Main-Board A-Share Daily Returns: Mixed CDF with Limit Atoms")
    ax.set_xlabel("Daily Simple Return")
    ax.set_ylabel("CDF F(r)")
    ax.legend(loc="upper left")

    fig.tight_layout()
    return save_figure(fig, f"{prefix}_m05_mixed_cdf.png", cfg=cfg)
