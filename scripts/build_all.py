"""End-to-end headless runner for data cleaning and Modules 1-5 (v1)."""

from __future__ import annotations

from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from rdt.clean_ashares import clean_ashares_data
from rdt.clean_btc import clean_btc_data
from rdt.config import DEFAULT_CONFIG, ProjectConfig
from rdt.io import (
    load_btc_raw,
    load_resset_raw,
    save_clean_ashares,
    save_clean_btc,
)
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


def run_pipeline(cfg: ProjectConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    # Step 0: Clean raw datasets
    btc_raw = load_btc_raw(cfg=cfg)
    ashares_raw = load_resset_raw(cfg=cfg)
    btc_df, btc_audit = clean_btc_data(btc_raw, cfg=cfg)
    ashares_df, ashares_audit = clean_ashares_data(ashares_raw, cfg=cfg)
    save_clean_btc(btc_df, cfg=cfg)
    save_clean_ashares(ashares_df, cfg=cfg)

    results = []

    # Module 1: Binomial exact test & power
    m1_res, m1_summary = run_exact_binomial(btc_df, alpha=cfg.alpha, zero_policy="drop")
    m1_annual = annual_binomial_breakdown(btc_df, alpha=cfg.alpha, zero_policy="drop")
    m1_power = compute_power_curve(n=m1_res.sample_size, alpha=cfg.alpha)
    save_table(m1_summary, "v1_m01_binomial_summary", caption="Module 1: Exact Binomial Test (BTC)", label="tab:m1", cfg=cfg)
    save_table(m1_annual, "v1_m01_binomial_annual", caption="Module 1: Annual Up-Day Proportions (BTC)", label="tab:m1_annual", cfg=cfg)
    plot_m1_power_and_proportions(m1_power, m1_annual, m1_res.statistic, cfg=cfg)
    results.append(m1_res)

    # Module 2: Geometric & memorylessness
    up_streaks = extract_streaks(btc_df["sign"], target=1)
    down_streaks = extract_streaks(btc_df["sign"], target=-1)
    _, up_fit_df = fit_geometric(up_streaks)
    _, down_fit_df = fit_geometric(down_streaks)
    m2_up_res, m2_up_tbl = test_memoryless_property(up_streaks, direction_label="up", alpha=cfg.alpha)
    m2_dn_res, m2_dn_tbl = test_memoryless_property(down_streaks, direction_label="down", alpha=cfg.alpha)
    save_table(pd.concat([m2_up_tbl, m2_dn_tbl], ignore_index=True), "v1_m02_memoryless_table", caption="Module 2: Geometric Memoryless Property (BTC)", label="tab:m2", cfg=cfg)
    plot_m2_streak_survival(up_fit_df, down_fit_df, cfg=cfg)
    results.extend([m2_up_res, m2_dn_res])

    # Module 3: Poisson arrival & dispersion
    counts_df, cutoff = count_extreme_arrivals(btc_df, threshold=cfg.extreme_abs_threshold, freq=cfg.extreme_freq)
    m3_res, m3_summary, m3_freq = poisson_dispersion_analysis(counts_df, cutoff=cutoff, alpha=cfg.alpha)
    save_table(m3_summary, "v1_m03_poisson_dispersion", caption="Module 3: Poisson Dispersion Test (BTC)", label="tab:m3", cfg=cfg)
    save_table(m3_freq, "v1_m03_poisson_frequencies", caption="Module 3: Observed vs. Poisson Frequencies (BTC)", label="tab:m3_freq", cfg=cfg)
    plot_m3_poisson_arrivals(counts_df, m3_freq, cfg=cfg)
    results.append(m3_res)

    # Module 4: Normal vs. Laplace vs. Cauchy CDFs
    fits = fit_tail_candidates(btc_df["ret_simple"])
    m4_res, m4_fits, m4_quantiles = compare_cdfs(btc_df["ret_simple"], fits=fits, alpha=cfg.alpha)
    save_table(m4_fits, "v1_m04_cdf_fits", caption="Module 4: Candidate Distribution CDF Fits (BTC)", label="tab:m4_fits", cfg=cfg)
    save_table(m4_quantiles, "v1_m04_tail_quantiles", caption="Module 4: Empirical vs. Theoretical Tail Quantiles (BTC)", label="tab:m4_q", cfg=cfg)
    plot_m4_cdf_and_tails(btc_df["ret_simple"], fits=fits, cfg=cfg)
    results.append(m4_res)

    # Module 5: Mixed CDF with atoms at China A-share price limits
    m5_res, m5_atoms, m5_grid = build_mixed_cdf(ashares_df, limit=cfg.main_board_limit, exclude_st=True, alpha=cfg.alpha)
    save_table(m5_atoms, "v1_m05_limit_atoms", caption="Module 5: China Main-Board A-Share Price-Limit Atom Masses", label="tab:m5", cfg=cfg)
    plot_m5_mixed_cdf(m5_grid, limit=cfg.main_board_limit, cfg=cfg)
    results.append(m5_res)

    master = pd.DataFrame([r.to_dict() for r in results])
    save_table(master, "v1_master_summary", caption="Master Summary of v1 Coin-Flip Return Distribution Tests", label="tab:master", cfg=cfg)
    print("BTC audit:", btc_audit)
    print("A-shares audit:", ashares_audit)
    return master


if __name__ == "__main__":
    summary_df = run_pipeline()
    print(summary_df[["module", "asset", "statistic_name", "statistic", "p_value", "reject_null"]].to_string(index=False))
