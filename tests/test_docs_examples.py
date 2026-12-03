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

ROOT = Path(__file__).resolve().parent.parent
COMMITTED_FIGURE = ROOT / "examples" / "plots" / "quickstart_pipeline.png"


def test_full_pipeline_with_diagnostic_plot(tmp_path):
    """Run the documented quickstart end to end and produce its 4-panel plot."""
    rng = np.random.default_rng(42)
    n = 400
    phase = np.sort(rng.uniform(0.0, 1.0, n))
    primary = 0.7 * np.exp(-((phase - 0.5) ** 2) / (2 * 0.02**2))
    secondary = 0.15 * (
        np.exp(-((phase - 0.0) ** 2) / (2 * 0.03**2))
        + np.exp(-((phase - 1.0) ** 2) / (2 * 0.03**2))
    )
    flux = 1.0 - primary - secondary + rng.normal(0.0, 0.01, n)

    result, x0_boot, x0_grid, sigma2 = find_minimum(
        phase, flux,
        pts_per_knot=10,
        degree=3,
        n_scan=200,
        n_bootstrap=60,
        n_scan_boot=80,
        rng=np.random.default_rng(123),
        return_samples=True,
        return_scan=True,
    )

    plot_data = prepare_plot_data(
        phase, flux, None, result.x0, x0_grid, sigma2, 10, 3, 0.05,
    )
    fig = plot_all(
        phase, flux, plot_data["spl1"], plot_data["xr"], plot_data["spl2"],
        result.x0, result.x0_std, x0_grid, sigma2,
        plot_data["spl_sigma"], x0_boot,
        xlabel="Phase", ylabel="Relative flux",
        fit_window_lo=plot_data["fit_window_lo"],
        fit_window_hi=plot_data["fit_window_hi"],
    )

    assert len(fig.axes) == 3  # main, σ₂ scan, bootstrap histogram
    assert len(x0_boot) == 60
    assert result.x0 == pytest.approx(0.5, abs=0.01)
    assert result.x0_lo < result.x0 < result.x0_hi

    out = tmp_path / "quickstart_pipeline.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    if os.environ.get("REFLECTION_WRITE_DOCS") == "1":
        COMMITTED_FIGURE.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, COMMITTED_FIGURE)
