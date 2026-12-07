"""Lecture Note 2 statistical test modules (v1)."""

from .m1_binomial import run_exact_binomial, annual_binomial_breakdown, compute_power_curve
from .m2_geometric import extract_streaks, fit_geometric, test_memoryless_property
from .m3_poisson import count_extreme_arrivals, poisson_dispersion_analysis
from .m4_tails import fit_tail_candidates, compare_cdfs

__all__ = [
    "run_exact_binomial",
    "annual_binomial_breakdown",
    "compute_power_curve",
    "extract_streaks",
    "fit_geometric",
    "test_memoryless_property",
    "count_extreme_arrivals",
    "poisson_dispersion_analysis",
    "fit_tail_candidates",
    "compare_cdfs",
]
