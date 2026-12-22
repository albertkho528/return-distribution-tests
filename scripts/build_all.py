"""Build tables and figures from prices or the published annual totals."""

import argparse
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from rdt import DEFAULT_CONFIG, ProjectConfig, analyze, annual_totals
from rdt.clean_btc import clean_btc_data
from rdt.io import load_btc_raw, save_clean_btc
from rdt.tables import save_table
from rdt.viz import plot_results


def run_pipeline(cfg: ProjectConfig = DEFAULT_CONFIG, *, source=None, offline=False):
    if offline and source is not None:
        raise ValueError("Choose an input CSV or offline mode.")
    if offline:
        annual = pd.read_csv(cfg.output_tables / "annual.csv", float_precision="round_trip")
    else:
        daily, audit = clean_btc_data(load_btc_raw(source, cfg), cfg)
        annual = annual_totals(daily)

    results, steps = analyze(annual, cfg.alpha)
    if not offline:
        save_clean_btc(daily, cfg=cfg)
        print(audit)
        printable = annual[["year", "up", "down", "flat", "gain_sum", "loss_sum"]].copy()
        printable.columns = ["Year", "Up", "Down", "Flat", "Sum of gains", "Sum of loss sizes"]
        save_table(annual, "annual", "Daily return totals by calendar year", cfg=cfg,
                   print_view=printable)
    steps_view = pd.DataFrame({"Quantity": list(steps), "Value": list(steps.values())})
    save_table(pd.DataFrame([steps]), "calculations", cfg=cfg, print_view=steps_view,
               float_format="%.6f")
    summary = results[["test", "estimate", "unit", "p_value", "reject_null"]].copy()
    summary.columns = ["Test", "Estimate", "Unit", "Two-sided p", "Reject null"]
    summary["Reject null"] = summary["Reject null"].map({True: "Yes", False: "No"})
    save_table(results, "results", "Two-sided tests of daily Bitcoin returns",
               float_format="%.6f", cfg=cfg, print_view=summary)
    plot_results(results, steps, cfg.output_figures)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Use outputs/tables/annual.csv")
    mode.add_argument("--input", type=Path, help="Coin Metrics CSV (default data_raw/btc.csv)")
    args = parser.parse_args()
    result = run_pipeline(source=args.input, offline=args.offline)
    print(result[["test", "estimate", "unit", "p_value", "reject_null"]].to_string(index=False))
