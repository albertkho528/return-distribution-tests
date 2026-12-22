"""Build daily returns only from adjacent, validated calendar dates."""

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, ProjectConfig
from .io import BTC_CLEAN_COLS, validate_clean_btc


def clean_btc_data(raw_df: pd.DataFrame, cfg: ProjectConfig = DEFAULT_CONFIG):
    names = {c.lower(): c for c in raw_df}
    time = names.get("time") or names.get("date")
    price = names.get("priceusd") or names.get("price_usd") or names.get("close")
    if not time or not price:
        raise ValueError("Expected time and PriceUSD columns in the Coin Metrics CSV.")

    dates = pd.to_datetime(raw_df[time], format="mixed", utc=True, errors="raise")
    days = dates.dt.tz_localize(None).dt.normalize()
    if days.isna().any():
        raise ValueError("Missing date in price data.")
    start, end = pd.Timestamp(cfg.btc_start), pd.Timestamp(cfg.btc_end)
    if start > end:
        raise ValueError("Start must precede or equal end.")
    required = pd.date_range(start - pd.Timedelta(days=1), end, name="date")
    prices = pd.Series(raw_df[price].to_numpy(), index=days)
    prices = prices.loc[prices.index.isin(required)]
    if prices.index.has_duplicates:
        raise ValueError("Duplicate day in the sample or its starting price.")
    prices = pd.to_numeric(prices.reindex(required), errors="coerce").astype(float)
    bad = ~np.isfinite(prices) | (prices <= 0)
    if bad.any():
        raise ValueError(f"Missing or invalid price for {prices.index[bad][0].date()}.")

    df = prices.to_frame("price_usd")
    df["ret_simple"] = prices.diff() / prices.shift()
    df["ret_log"] = np.log(prices / prices.shift())
    df = df.iloc[1:].reset_index()
    df["abs_ret"] = df.ret_simple.abs()
    df["sign"] = np.sign(df.ret_simple).astype(int)
    df["is_up"] = (df["sign"] > 0).astype(int)
    df = df[BTC_CLEAN_COLS]
    validate_clean_btc(df)
    audit = dict(n_rows=len(df), n_missing_calendar_days=0,
                 n_up_days=int(df.is_up.sum()), n_down_days=int((df.sign < 0).sum()),
                 n_zero_days=int((df.sign == 0).sum()))
    return df, audit
