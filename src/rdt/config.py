"""Centralized paths, sample windows, and statistical parameters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def _default_root() -> Path:
    source_root = Path(__file__).resolve().parents[2]
    cwd = Path.cwd()
    for candidate in (source_root, cwd, *cwd.parents):
        if (candidate / "pyproject.toml").is_file() and (candidate / "scripts" / "build_all.py").is_file():
            return candidate
    return cwd


@dataclass(frozen=True)
class ProjectConfig:
    root_dir: Path = _default_root()
    btc_start: str = "2018-01-01"
    btc_end: str = "2025-12-31"
    ashares_start: str = "2024-01-01"
    ashares_end: str = "2025-12-31"
    alpha: float = 0.05
    extreme_abs_threshold: float = 0.05
    extreme_sigma_k: float = 2.0
    extreme_freq: str = "ME"
    main_board_limit: float = 0.10
    limit_tolerance: float = 0.002

    @property
    def data_raw(self) -> Path:
        return self.root_dir / "data_raw"

    @property
    def resset_raw_dir(self) -> Path:
        return self.data_raw / "resset"

    @property
    def btc_raw_path(self) -> Path:
        return self.data_raw / "btc.csv"

    @property
    def data_clean(self) -> Path:
        return self.root_dir / "data_clean"

    @property
    def btc_clean_path(self) -> Path:
        return self.data_clean / "btc_daily.csv"

    @property
    def ashares_clean_path(self) -> Path:
        return self.data_clean / "ashares_daily.csv"

    @property
    def output_figures(self) -> Path:
        return self.root_dir / "outputs" / "figures"

    @property
    def output_tables(self) -> Path:
        return self.root_dir / "outputs" / "tables"


DEFAULT_CONFIG = ProjectConfig()
