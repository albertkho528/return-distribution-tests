"""Cleaning and return derivation for Coin Metrics Bitcoin daily data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, ProjectConfig
from .io import BTC_CLEAN_COLS, validate_clean_btc


def clean_btc_data(
    raw_df: pd.DataFrame,
    cfg: ProjectConfig = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw Coin Metrics BTC CSV into the standardized btc_daily schema.

    Computes simple and log returns using the full available series prior to filtering
    to [btc_start, btc_end] so the first in-sample day retains a valid return whenever
    the prior day's price exists.
    """
    cols_lower = {c.lower(): c for c in raw_df.columns}
    date_col = cols_lower.get("time") or cols_lower.get("date")
    price_col = cols_lower.get("priceusd") or cols_lower.get("price_usd") or cols_lower.get("close")
    if date_col is None or price_col is None:
        raise ValueError(
            f"Expected date ('time'/'date') and price ('PriceUSD') columns; got {list(raw_df.columns)}"
        )

    df = raw_df[[date_col, price_col]].rename(columns={date_col: "date", price_col: "price_usd"}).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.tz_localize(None)
    df["price_usd"] = pd.to_numeric(df["price_usd"], errors="coerce")
    df = df.dropna(subset=["date", "price_usd"]).sort_values("date").drop_duplicates(subset=["date"])
    df = df[df["price_usd"] > 0].reset_index(drop=True)

    df["ret_simple"] = df["price_usd"].pct_change()
    df["ret_log"] = np.log(df["price_usd"] / df["price_usd"].shift(1))

    start_ts = pd.Timestamp(cfg.btc_start)
    end_ts = pd.Timestamp(cfg.btc_end)
    df = df[(df["date"] >= start_ts) & (df["date"] <= end_ts)].dropna(subset=["ret_simple", "ret_log"]).copy()

    df["abs_ret"] = df["ret_simple"].abs()
    df["sign"] = np.sign(df["ret_simple"]).astype(int)
    df["is_up"] = (df["ret_simple"] > 0).astype(int)
    df = df[BTC_CLEAN_COLS].reset_index(drop=True)

    validate_clean_btc(df)

    expected_days = (df["date"].max() - df["date"].min()).days + 1
    audit = {
        "n_rows": int(len(df)),
        "n_missing_calendar_days": int(expected_days - len(df)),
        "n_up_days": int((df["sign"] > 0).sum()),
        "n_down_days": int((df["sign"] < 0).sum()),
        "n_zero_days": int((df["sign"] == 0).sum()),
    }
    return df, audit
