"""Typed CSV I/O helpers and schema invariants for raw and cleaned datasets."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .config import DEFAULT_CONFIG, ProjectConfig

BTC_CLEAN_COLS = [
    "date",
    "price_usd",
    "ret_simple",
    "ret_log",
    "abs_ret",
    "sign",
    "is_up",
]

ASHARES_CLEAN_COLS = [
    "stkcd",
    "exchange",
    "date",
    "ret_simple",
    "is_st",
    "limit_pct",
    "limit_state",
]


def load_btc_raw(path: Path | None = None, cfg: ProjectConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    target = path or cfg.btc_raw_path
    if not target.exists():
        raise FileNotFoundError(
            f"Raw Bitcoin CSV not found at {target}. Download Coin Metrics btc.csv "
            "and place it in data_raw/btc.csv."
        )
    return pd.read_csv(target)


def load_resset_raw(directory: Path | None = None, cfg: ProjectConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    target_dir = directory or cfg.resset_raw_dir
    files = sorted(
        p for p in target_dir.glob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".txt"} and p.name != ".gitkeep"
    )
    if not files:
        raise FileNotFoundError(
            f"No RESSET DRESSTK CSV/TXT files found in {target_dir}. "
            "Export Shanghai & Shenzhen main-board daily stock data into data_raw/resset/."
        )
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
        except UnicodeDecodeError:
            df = pd.read_csv(f, encoding="gb18030", low_memory=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def save_clean_btc(df: pd.DataFrame, path: Path | None = None, cfg: ProjectConfig = DEFAULT_CONFIG) -> Path:
    validate_clean_btc(df)
    target = path or cfg.btc_clean_path
    target.parent.mkdir(parents=True, exist_ok=True)
    df[BTC_CLEAN_COLS].to_csv(target, index=False)
    return target


def load_clean_btc(path: Path | None = None, cfg: ProjectConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    target = path or cfg.btc_clean_path
    if not target.exists():
        raise FileNotFoundError(f"Clean BTC file not found at {target}. Run 00_data_prep first.")
    df = pd.read_csv(target, parse_dates=["date"])
    validate_clean_btc(df)
    return df


def validate_clean_btc(df: pd.DataFrame) -> None:
    missing = [c for c in BTC_CLEAN_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Clean BTC DataFrame missing required columns: {missing}")
    if df.empty:
        raise ValueError("Clean BTC DataFrame is empty.")
    if df["ret_simple"].isna().any() or df["ret_log"].isna().any():
        raise ValueError("Clean BTC DataFrame contains NaN returns.")
    if (df["price_usd"] <= 0).any():
        raise ValueError("Clean BTC DataFrame contains non-positive prices.")
    if not df["date"].is_monotonic_increasing:
        raise ValueError("Clean BTC dates must be strictly sorted ascending.")


def save_clean_ashares(df: pd.DataFrame, path: Path | None = None, cfg: ProjectConfig = DEFAULT_CONFIG) -> Path:
    validate_clean_ashares(df)
    target = path or cfg.ashares_clean_path
    target.parent.mkdir(parents=True, exist_ok=True)
    df[ASHARES_CLEAN_COLS].to_csv(target, index=False)
    return target


def load_clean_ashares(path: Path | None = None, cfg: ProjectConfig = DEFAULT_CONFIG) -> pd.DataFrame:
    target = path or cfg.ashares_clean_path
    if not target.exists():
        raise FileNotFoundError(f"Clean A-shares file not found at {target}. Run 00_data_prep first.")
    df = pd.read_csv(target, parse_dates=["date"], dtype={"stkcd": str})
    validate_clean_ashares(df)
    return df


def validate_clean_ashares(df: pd.DataFrame) -> None:
    missing = [c for c in ASHARES_CLEAN_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Clean A-shares DataFrame missing required columns: {missing}")
    if df.empty:
        raise ValueError("Clean A-shares DataFrame is empty.")
    if df["ret_simple"].isna().any():
        raise ValueError("Clean A-shares DataFrame contains NaN returns.")
    invalid_states = set(df["limit_state"].unique()) - {"down", "interior", "up"}
    if invalid_states:
        raise ValueError(f"Unexpected limit_state values: {invalid_states}")
