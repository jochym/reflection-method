"""Executable documentation example: full pipeline plus its diagnostic figure.

The figure saved here is the one embedded in the README. By default the test
writes to a temporary directory; set ``REFLECTION_WRITE_DOCS=1`` to refresh
the committed copy in ``examples/plots/``.
"""

import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from reflection_method import find_minimum, prepare_plot_data
from reflection_method.plot import plot_all
from tests.test_core import make_realistic_eclipsing

ROOT = Path(__file__).resolve().parent.parent
COMMITTED_FIGURE = ROOT / "examples" / "plots" / "quickstart_pipeline.png"


def test_full_pipeline_with_diagnostic_plot(tmp_path):
    """Run the documented quickstart end to end and produce its 4-panel plot.

    Uses make_realistic_eclipsing to mimic real AAVSO observations:
    - Single-night window with gaps
    - Heteroscedastic errors
    - Asymmetric eclipse from limb darkening
    - Magnitude scale (eclipse = maximum)
    """
    x, y, err = make_realistic_eclipsing(
        n=100, seed=42, min_time=50.0, duration=120.0,
        gap_prob=0.1, noise_base=0.005, noise_ratio=4.0, asymmetry=0.2,
    )
    w = 1.0 / err

    result, x0_boot, x0_grid, sigma2 = find_minimum(
        x, y, w=w,
        n_scan=200, n_bootstrap=60, n_scan_boot=80,
        find_peak=True, rng=np.random.default_rng(123),
        return_samples=True, return_scan=True,
    )

    plot_data = prepare_plot_data(
        x, y, w, result.x0, x0_grid, sigma2, 10, 3, 0.05,
    )
    fig = plot_all(
        x, y, plot_data["spl1"], plot_data["xr"], plot_data["spl2"],
        result.x0, result.x0_std, x0_grid, sigma2,
        plot_data["spl_sigma"], x0_boot,
        xlabel="Time", ylabel="magnitude", x_unit="min",
        invert_y=True,
        fit_window_lo=plot_data["fit_window_lo"],
        fit_window_hi=plot_data["fit_window_hi"],
    )

    assert len(fig.axes) == 3  # main, σ₂ scan, bootstrap histogram
    assert len(x0_boot) == 60
    assert result.x0_lo < result.x0 < result.x0_hi
    assert result.n_points > 50

    out = tmp_path / "quickstart_pipeline.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    if os.environ.get("REFLECTION_WRITE_DOCS") == "1":
        COMMITTED_FIGURE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, COMMITTED_FIGURE)
