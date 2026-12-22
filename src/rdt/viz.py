"""Figures for the three questions. No network or interactive display needed."""

import numpy as np
from scipy import stats
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

INK = "#122e3b"
TEAL = "#00756c"
GRAY = "#a5b9c0"


def plot_results(results, steps, folder):
    folder.mkdir(parents=True, exist_ok=True)
    sign, gap, mean = (row for _, row in results.iterrows())

    def axis(title):
        fig, ax = plt.subplots(figsize=(7.6, 3.5), layout="constrained")
        ax.set_title(title, loc="left", fontweight="bold", color=INK, pad=14)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRAY)
        ax.tick_params(length=0, colors=INK, pad=7)
        ax.set_axisbelow(True)
        return fig, ax

    def save(fig, name):
        fig.savefig(folder / (name + ".png"), dpi=145)
        plt.close(fig)

    n, k = int(sign.n), int(sign.statistic)
    distance = abs(k - n / 2)
    span = max(2.3 * np.sqrt(n), distance + np.sqrt(n))
    x = np.arange(max(0, int(n/2 - span)), min(n, int(n/2 + span)) + 1)
    prob = stats.binom.pmf(x, n, 0.5)
    tail = abs(x - n / 2) >= distance
    fig, ax = axis(f"Up days under a fair coin   ·   two-sided p = {sign.p_value:.2%}")
    ax.bar(x, prob, width=1, color=np.where(tail, TEAL, GRAY))
    ax.set_xlabel(f"Number of up days in {n:,} trials", labelpad=8)
    ax.set_ylabel("Probability of each count")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    ax.set_xticks(sorted({min(k, n-k), n/2, max(k, n-k)}))
    save(fig, "01_binomial")

    fig, ax = axis(f"Average daily move   ·   Welch p = {gap.p_value:.2%}")
    values = [steps["gain"], steps["loss"]]
    bars = ax.bar(["Up days", "Down days"], values, color=[TEAL, INK], width=.55)
    ax.set_ylim(0, max(values)*1.2)
    ax.bar_label(bars, labels=[f"{v:.4f}%" for v in values], padding=6, color=INK)
    ax.set_ylabel("Absolute return (%)")
    ax.grid(axis="y", alpha=.23)
    save(fig, "02_sizes")

    fig, ax = axis(f"Mean daily return   ·   one-sample p = {mean.p_value:.2%}")
    low, high, mid = mean.ci_low, mean.ci_high, mean.estimate
    ax.axvline(0, color=INK, linestyle="--", linewidth=1)
    ax.errorbar(mid, 0, xerr=[[mid-low], [high-mid]], fmt="o", color=TEAL,
                markersize=9, capsize=12, linewidth=2.5)
    for value, y in [(low, -.22), (high, -.22), (mid, .24)]:
        ax.text(value, y, f"{value:+.4f}%", ha="center", color=INK, weight="bold",
                bbox=dict(facecolor="white", edgecolor="none", pad=2))
    ax.set_ylim(-.65, .65)
    ax.margins(x=.16)
    ax.set_yticks([])
    ax.set_xlabel(f"Daily return (%) with a {1 - mean.alpha:.0%} confidence interval")
    save(fig, "03_mean")
