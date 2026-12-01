"""Lecture Note 2 statistical test modules (v1)."""

from .m1_binomial import run_exact_binomial, annual_binomial_breakdown, compute_power_curve
from .m2_geometric import extract_streaks, fit_geometric, test_memoryless_property
from .m3_poisson import count_extreme_arrivals, poisson_dispersion_analysis
from .m4_tails import fit_tail_candidates, compare_cdfs
from .m5_mixed_cdf import estimate_limit_atoms, build_mixed_cdf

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
    "estimate_limit_atoms",
    "build_mixed_cdf",
]
