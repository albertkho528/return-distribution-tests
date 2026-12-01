"""Cleaning and price-limit classification for RESSET DRESSTK China A-share data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT_CONFIG, ProjectConfig
from .io import ASHARES_CLEAN_COLS, validate_clean_ashares

SSE_MAIN_PREFIXES = ("600", "601", "603", "605")
SZSE_MAIN_PREFIXES = ("000", "001", "002", "003")


def _pick_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _classify_exchange(stkcd: str) -> str | None:
    if stkcd.startswith(SSE_MAIN_PREFIXES):
        return "SSE"
    if stkcd.startswith(SZSE_MAIN_PREFIXES):
        return "SZSE"
    return None


def clean_ashares_data(
    raw_df: pd.DataFrame,
    cfg: ProjectConfig = DEFAULT_CONFIG,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean RESSET DRESSTK data into the standardized ashares_daily schema.

    Filters to Shanghai and Shenzhen main-board A-shares, removes suspended/zero-volume
    observations, flags ST/*ST stocks, and classifies daily returns into lower-limit,
    interior, and upper-limit states around the +/-10% main-board price limit.
    """
    stk_col = _pick_column(raw_df, ("Stkcd", "code", "stkcd", "Symbol"))
    date_col = _pick_column(raw_df, ("Date", "Trddt", "date", "TradingDate"))
    ret_col = _pick_column(raw_df, ("Dret", "Dretwd", "Dretnd", "ret_simple", "Return"))
    close_col = _pick_column(raw_df, ("Clpr", "Clsprc", "close"))
    name_col = _pick_column(raw_df, ("Lstknm", "Stknm", "name", "ShortName"))
    status_col = _pick_column(raw_df, ("Listedstate",))
    vol_col = _pick_column(raw_df, ("Trdvol", "Dvol", "Vol", "volume"))

    if stk_col is None or date_col is None or (ret_col is None and close_col is None):
        raise ValueError(
            "RESSET data must include stock code (Stkcd), date (Date/Trddt), and "
            f"return (Dret/Dretwd) or close price (Clpr). Found: {list(raw_df.columns)}"
        )

    df = raw_df.copy()
    df["stkcd"] = df[stk_col].astype(str).str.strip().str.replace(r"\.0$", "", regex=True).str.zfill(6)
    df["date"] = pd.to_datetime(df[date_col], errors="coerce").dt.tz_localize(None)
    df["exchange"] = df["stkcd"].map(_classify_exchange)

    n_raw = len(df)
    df = df.loc[df["stkcd"].str.fullmatch(r"[0-9]{6}", na=False)].dropna(subset=["date", "exchange"]).copy()

    if vol_col is not None:
        df["_vol"] = pd.to_numeric(df[vol_col], errors="coerce")
        df = df[df["_vol"].isna() | (df["_vol"] > 0)].copy()

    df = df.sort_values(["stkcd", "date"]).drop_duplicates(subset=["stkcd", "date"])

    if ret_col is not None:
        df["ret_simple"] = pd.to_numeric(df[ret_col], errors="coerce")
    else:
        df["_close"] = pd.to_numeric(df[close_col], errors="coerce")
        df["_close"] = df["_close"].where(np.isfinite(df["_close"]) & (df["_close"] > 0))
        df["ret_simple"] = df.groupby("stkcd")["_close"].pct_change(fill_method=None)

    start_ts = pd.Timestamp(cfg.ashares_start)
    end_ts = pd.Timestamp(cfg.ashares_end)
    df = df[df["date"].between(start_ts, end_ts) & np.isfinite(df["ret_simple"])].copy()

    if name_col is not None:
        df["is_st"] = df[name_col].astype("string").str.strip().str.upper().str.startswith(("ST", "*ST"), na=False)
    else:
        df["is_st"] = False
    if status_col is not None:
        status = df[status_col].astype("string").str.strip().str.upper()
        df["is_st"] = status.isin(["ST", "*ST"]) | (df["is_st"] & ~status.eq("NORM").fillna(False))

    df["limit_pct"] = np.where(df["is_st"], 0.05, cfg.main_board_limit)
    tol = cfg.limit_tolerance

    at_up = df["ret_simple"].between(df["limit_pct"] - tol, df["limit_pct"] + tol)
    at_down = df["ret_simple"].between(-df["limit_pct"] - tol, -df["limit_pct"] + tol)
    df["limit_state"] = np.select([at_down, at_up], ["down", "up"], default="interior")

    df = df[ASHARES_CLEAN_COLS].reset_index(drop=True)
    validate_clean_ashares(df)

    audit = {
        "n_raw_rows": int(n_raw),
        "n_clean_rows": int(len(df)),
        "n_stocks": int(df["stkcd"].nunique()),
        "n_st_rows": int(df["is_st"].sum()),
        "n_up_limit_rows": int((df["limit_state"] == "up").sum()),
        "n_down_limit_rows": int((df["limit_state"] == "down").sum()),
    }
    return df, audit
