"""Shared data contracts for v1 and v2 statistical test results."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class TestResult:
    module: str
    version: str
    asset: str
    assumption: str
    method: str
    statistic_name: str
    statistic: float
    p_value: float | None
    alpha: float
    reject_null: bool | None
    sample_size: int
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
