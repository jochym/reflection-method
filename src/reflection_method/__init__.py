"""reflection-method: Eclipsing binary minimum finder using the reflection method.

This library provides a functional API for finding the minimum of an
eclipsing star's light curve using the reflection method (symmetry about
the eclipse minimum).

All functions operate on linear time units (JD, HJD, MJD, phase, minutes, etc.).
The library performs no I/O or time conversion.
"""

from .core import (
    fit_spline,
    spline_variance,
    combine,
    find_x0,
    refine_x0_minimum,
    prepare_plot_data,
    bootstrap_x0,
    find_minimum,
)
from .result import MinimumResult

try:
    from .plot import plot_original_spline, plot_scan, plot_all
except ImportError:
    plot_original_spline = plot_scan = plot_all = None

__version__ = "0.3.0"

__all__ = [
    "MinimumResult",
    "fit_spline",
    "spline_variance",
    "combine",
    "find_x0",
    "refine_x0_minimum",
    "prepare_plot_data",
    "bootstrap_x0",
    "find_minimum",
]

if plot_all is not None:
    __all__.extend([
        "plot_original_spline",
        "plot_scan",
        "plot_all",
    ])