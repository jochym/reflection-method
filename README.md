# reflection-method

Eclipsing binary minimum finder using the **reflection method** (symmetry about the eclipse minimum).

## What is this for?

About half of all stars are members of binary or multiple systems. When the
orbital plane of such a system is seen close to edge-on, the two stars
periodically **eclipse** each other: one star passes in front of the other
and briefly blocks part of its light. Seen from Earth, the star's brightness
dips and recovers — this dip is called an *eclipse* (or *minimum*), and a
plot of brightness against time is a *light curve*.

Measuring the exact moment of an eclipse minimum is one of the most important
and frequently performed tasks in stellar astronomy:

- it pins down the **period** of the system when combined with other
  eclipses (eclipse timings),
- small, periodic shifts in the timing betray the presence of a third body
  (*light-time effect*), apsidal motion, or mass exchange,
- it is the standard measurement made by thousands of **amateur observers**
  of variable stars who submit their data to databases like the AAVSO.

This is harder than it sounds. Real light curves are unevenly sampled, noisy,
and the minimum is often sampled by only a handful of points. Simply picking
the dimmest observation is meaningless — the noise can easily shift it by
minutes. Instead, one needs a robust way to use *all* points in the dip to
estimate the minimum and its uncertainty.

## How does it work?

The reflection method exploits the **symmetry of an eclipse**: the light
curve just before the minimum is a mirror image of the curve just after it.
The algorithm therefore:

1. Fits a smooth B-spline to the observed light curve.
2. Picks a trial moment `x₀` and **reflects every point about it**
   (`x → 2x₀ − x`), merging the reflected points with the original ones.
3. Fits a spline to the combined dataset and measures the residual
   standard deviation σ₂ — weighted in σ units when per-point errors are
   supplied as `w = 1/sigma`.
4. Repeats steps 2–3 for a grid of trial values: the true minimum is the
   `x₀` that makes the combined data **most symmetric**, i.e. minimises σ₂.
   The grid minimum is refined with a **local polynomial fit** to the σ₂
   curve — a quartic fitted inside a narrow window around the grid minimum
   (a parabola when fewer points are available). This is more stable than
   interpolating the σ₂ curve with a spline, which can produce spurious
   minima when the curve is flat near the minimum.
5. Quantifies the uncertainty with a **bootstrap**: residuals are resampled
   (per-point with a random sign when weights are supplied, otherwise pooled),
   the whole search is repeated, and the spread of the resulting `x₀`
   estimates gives the standard error and a 68% confidence interval.

The method is a modern, statistically well-founded descendant of the classic
Kwee–van Woerden algorithm (1956) and works with arbitrary, non-uniformly
sampled data, without folding the light curve.

## Who is it for?

- **Amateur variable-star observers** who want the minimum time of their
  latest observation run and an honest error bar on it — the
  [command-line interface](#cli) takes an AAVSO-format CSV and prints a
  ready-to-report time.
- **Astronomers and students** who need the algorithm in their own pipeline —
  the core is a pure, dependency-light Python API with no I/O.
- **Anyone** curious how an eclipse-minimum timing can be extracted from a
  noisy light curve.

## Installation

The package is not yet published to PyPI. Install directly from GitHub:

```bash
# Core library only (numpy, scipy)
pip install git+https://github.com/jochym/reflection-method.git

# With plotting (matplotlib)
pip install "git+https://github.com/jochym/reflection-method.git[plot]"

# With CLI (click)
pip install "git+https://github.com/jochym/reflection-method.git[cli]"

# Full
pip install "git+https://github.com/jochym/reflection-method.git[plot,cli]"
```

### From source (development)

```bash
git clone https://github.com/jochym/reflection-method.git
cd reflection-method
pip install -e ".[plot,cli]"
```

A PyPI release will be available after the first tagged release (see [Release Process](#release-process)).

## Quickstart

```python
import numpy as np
from reflection_method import find_minimum

# x, y in any linear time units (JD, HJD, MJD, phase, minutes...)
x = np.array([...])  # time
y = np.array([...])  # magnitude (logarithmic scale)

# An eclipse is a *maximum* of the magnitude light curve -> find_peak=True
result = find_minimum(x, y, pts_per_knot=10, degree=3, n_bootstrap=60, find_peak=True)

print(f"Minimum at x0 = {result.x0:.4f} ± {result.x0_std:.4f}")
print(f"68% CI: [{result.x0_lo:.4f}, {result.x0_hi:.4f}]")
```

Result is a frozen `MinimumResult` dataclass with all values in the **same units as input `x`**. The library performs no time conversion. If your data is already in **flux units** (eclipse = dip = minimum of `y`), simply omit `find_peak=True`.

## Algorithm

1. Fit a low-order spline to the original data
2. Scan reflection point `x0` — for each candidate, reflect all points about `x0`, combine with original, refit spline, compute residual standard deviation `σ₂` (weighted when `w` is supplied)
3. Refine the grid minimum with a local polynomial fit to `σ₂` (quartic by default; see `parabola_window`)
4. Bootstrap uncertainty: resample residuals, repeat scan, compute percentiles

## Examples

### Python API

See [`examples/quickstart.py`](examples/quickstart.py) for a minimal script.

See [`examples/plot_aavso.py`](examples/plot_aavso.py) for a full worked
example on **real AAVSO photometry**: it loads two stars, finds each primary
minimum **directly on the magnitude scale** (`find_peak=True`), and saves the
diagnostic figures to `examples/plots/`:

```bash
pip install "reflection-method[plot]"
python examples/plot_aavso.py
```

See [`examples/notebook/example.ipynb`](examples/notebook/example.ipynb) for a full Jupyter notebook with step-by-step walkthrough and plotting.

### Full pipeline with diagnostics (test-backed)

The figure below comes from
[`tests/test_docs_examples.py`](tests/test_docs_examples.py), which runs a
**realistic ground-based light curve** end to end and asserts the recovered
minimum. It is the canonical, executed version of the documented example;
the notebook follows the same `find_minimum(..., return_scan=True)` and
`prepare_plot_data` path.

The synthetic data mimics real AAVSO observations:
- Single-night window with gaps
- Heteroscedastic errors (larger at edges)
- Asymmetric eclipse from limb darkening
- Magnitude scale (eclipse = maximum)

![Quickstart pipeline: light curve, σ₂ scan and bootstrap distribution](https://raw.githubusercontent.com/jochym/reflection-method/main/examples/plots/quickstart_pipeline.png)

Regenerate the committed image with:

```bash
REFLECTION_WRITE_DOCS=1 python -m pytest tests/test_docs_examples.py
```

### Results on real AAVSO data

Eclipse minimum of **V500 Peg** (2026-08-08, 120 points) — `x0 = 94.86 ± 0.17 min`
from start, i.e. `2026-08-08T22:14:03Z`:

![V500 Peg reflection-method diagnostics](https://raw.githubusercontent.com/jochym/reflection-method/main/examples/plots/V500_result.png)

Eclipse minimum of **V456 Cyg** (2026-07-29, 142 points) — `x0 = 54.69 ± 0.14 min`
from start, i.e. `2026-07-29T21:57:23Z`:

![V456 Cyg reflection-method diagnostics](https://raw.githubusercontent.com/jochym/reflection-method/main/examples/plots/V456_result.png)

Both stars' eclipses aligned to their detected minima:

![Comparison of V500 Peg and V456 Cyg minima](https://raw.githubusercontent.com/jochym/reflection-method/main/examples/plots/comparison.png)

### CLI

```bash
# Install with CLI and plotting (from GitHub until PyPI release)
pip install "git+https://github.com/jochym/reflection-method.git[plot,cli]"

# Run on the included V500 Peg test fixture (reproduces the plot in this README)
reflection-method tests/fixtures/V500_Peg_2461261_2026-08-08_G.aavso.txt \
    -x DATE-OBS -y MAG -w MAG_ERR \
    -t iso -k 10 -d 3 -n 200 -b 60 -s 42 \
    -p v500_result.png
```

YAML output (default, human-readable):

```bash
reflection-method tests/fixtures/V500_Peg_2461261_2026-08-08_G.aavso.txt \
    -x DATE-OBS -y MAG -w MAG_ERR \
    -t iso -k 10 -d 3 -n 200 -b 60 -s 42
```

JSON output for scripting:

```bash
reflection-method tests/fixtures/V500_Peg_2461261_2026-08-08_G.aavso.txt \
    -x DATE-OBS -y MAG -w MAG_ERR \
    -t iso -k 10 -d 3 -n 200 -b 60 -s 42 --format json
```

**CLI Options:**

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--x-col` | `-x` | `DATE-OBS` | Time column name |
| `--y-col` | `-y` | `MAG` | Magnitude column name |
| `--w-col` | `-w` | (none) | Weight/error column name |
| `--time-format` | `-t` | `iso` | `iso` (DATE-OBS→UTC) or `jd` (Julian Date) |
| `--pts-per-knot` | `-k` | `10` | Points per spline knot |
| `--degree` | `-d` | `3` | Spline degree (1-5) |
| `--n-scan` | `-n` | `200` | Scan resolution for x₀ search |
| `--x0-window` | `-W` | `0.1` | Scan window as fraction of x-range |
| `--parabola-window` | `-P` | `0.05` | Fit window for polynomial refinement, as fraction of scan range |
| `--n-bootstrap` | `-b` | `60` | Bootstrap iterations |
| `--n-scan-boot` | `-B` | `80` | Scan resolution per bootstrap iteration |
| `--seed` | `-s` | (none) | Random seed for reproducibility |
| `--output`, `-o` | — | stdout | Output file (format set by `--format`) |
| `--plot` | `-p` | (none) | Save 4-panel plot to file |
| `--plot-format` | `-F` | `png` | `png`, `pdf`, `svg` |
| `--format` | — | `yaml` | `yaml` (human-readable) or `json` (machine-readable) |
| `--conservative-ci` | — | off | Inflate CIs ~2.4× to compensate for known bootstrap undercoverage; factor is scenario-dependent (see `validation_summary.json`) |

**Output YAML (default) includes:**

```yaml
x0: 94.86194335135798
x0_std: 0.17109769482858908
x0_lo: 94.70813527584849
x0_hi: 95.06582529422745
sigma_min: 0.013983038037592096
n_points: 120
n_bootstrap: 60
utc_time: '2026-08-08T22:14:03Z'
utc_uncertainty_s: 10.265861689715345
input_file: tests/fixtures/V500_Peg_2461261_2026-08-08_G.aavso.txt
time_format: iso
parameters:
  pts_per_knot: 10
  degree: 3
  n_scan: 200
  x0_window: 0.1
  parabola_window: 0.05
  n_bootstrap: 60
  n_scan_boot: 80
```

Use `--format json` for JSON output (e.g., for scripting).

The CLI handles:
- AAVSO extended format (comments, header in `#NAME,DATE-OBS,...` line)
- Time formats: `iso` (DATE-OBS→minutes + UTC), `jd`
- Magnitudes used directly on the logarithmic scale (the eclipse is a *maximum*
  of the magnitude light curve; the algorithm runs with `find_peak=True`)
- Weights from `MAG_ERR`
- `--seed` for reproducible bootstrap

## API Reference

### Core functions

```python
from reflection_method import (
    fit_spline,        # Fit LSQ spline to data
    find_x0,           # Scan x0 to minimize σ₂
    refine_x0_minimum, # Local polynomial refinement of the σ₂ minimum
    prepare_plot_data, # Intermediate arrays for plot_all
    bootstrap_x0,      # Residual bootstrap uncertainty
    find_minimum,      # Full pipeline
    MinimumResult,     # Result container
)
```

### Result type

```python
MinimumResult(
    x0: float,           # reflection point (input units)
    x0_std: float,       # bootstrap std (input units)
    x0_lo: float,        # 16th percentile (input units)
    x0_hi: float,        # 84th percentile (input units)
    sigma_min: float,    # minimum σ₂
    n_points: int,       # data points used
    n_bootstrap: int,    # bootstrap iterations
)
```

### Plotting (optional `[plot]` extra)

```python
from reflection_method.plot import plot_all, plot_original_spline, plot_scan

fig = plot_all(
    x, y, spl1, xr, spl2,
    x0_opt, x0_std,
    x0_grid, sigma2, spl_sigma, x0_boot,
    xlabel="Time", ylabel="magnitude", x_unit="min", invert_y=True
)
fig.savefig("output.png", dpi=150, bbox_inches="tight")
```

`invert_y=True` shows the magnitude axis with brighter stars on top, the
standard convention. Pass `find_peak=True` to `find_minimum` when working
with magnitudes (eclipse = maximum of the light curve).

### Reproducibility

Pass `rng=np.random.default_rng(seed)` to `find_minimum` or `bootstrap_x0`.

## Requirements

- Python ≥ 3.10
- numpy ≥ 1.24
- scipy ≥ 1.10

Optional:
- matplotlib ≥ 3.7 (`[plot]` extra)
- click ≥ 8.1 (`[cli]` extra)

## Validation & Benchmarking

The algorithm is continuously validated against realistic synthetic data via
[`tests/validation_summary.py`](tests/validation_summary.py). On one
known-truth synthetic curve, many trials are run with realistic measurement
issues (non-uniform time sampling, per-point measurement error, missing
segments). The script produces **real bootstrap outputs** (no invented
numbers) as `examples/plots/validation_summary.png` + `.json` measuring:

- **Bias**: mean error `x0_est - x0_true`
- **Empirical std** (sigma_err): actual scatter of the estimated minimum across trials
- **Mean reported std**: average reported bootstrap accuracy across trials
- **Std of reported std**: spread of reported accuracy across trials (is it stable?)
- **Calibration ratio**: empirical std vs mean reported bootstrap std (1.0 = calibrated)
- **CI coverage**: how often the true minimum falls within the reported 68% CI
- **RMSE**: root-mean-square error
- **n_outliers**: trial-level outliers removed from the histogram/statistics

Trial-level outliers in the estimated minimum are removed *from the histogram
and summary statistics* with a robust **MAD** rule (`|x - median| > k * sigma_MAD`,
k=3, scaled MAD, IQR fallback); `+/-sigma` lines are computed from trials;
histograms show shaded `+/-mean reported std` and `+/-std of reported std`
bands; a text column under each histogram lists the measured metrics. Excluded
trials are **not discarded silently**: each is saved with its data, result and
a library-produced diagnostic figure under `examples/plots/validation_outliers/`
(**local diagnostics, not committed to git**), and counted in `n_outliers`;
unfiltered `*_full` values are kept in `validation_summary.json`.

**Initial guess:** `initial_guess_method="data"` is the default — the lowest
measured `y` (highest when `find_peak`) plus its two adjacent points, mean
time — which removes the earlier spline-wing initial-guess failure and
noticeably reduces outliers. `"spline"` restores the previous spline-argmin
guess; an explicit `x0_initial_guess` overrides.

**Current results** (measured, not invented; n=80 trials per regime):

| regime | n_outliers | bias | sigma_err | mean reported sigma | calibration ratio | CI coverage | RMSE |
|---|---|---|---|---|---|---|---|
| uniform, no gaps | 4 | 0.045 | 0.239 (cleaned 0.199) | 0.104 | ~1.9 | ~0.50 | 0.207 |
| realistic | 3 | 0.099 | 1.53 (cleaned 1.35) | 0.458 | ~3.0 | ~0.26 | 1.35 |

The bootstrap CIs **undercover**: on a known-truth synthetic curve the 68% CI
contains the truth ~50% of the time with uniform sampling and ~26% under
realistic conditions (non-uniform sampling, per-point error, gaps); reported
uncertainties are ~2-3x smaller than the actual scatter (not 2-7x). The new
`initial_guess_method="data"` fixes the *point-estimate* wing failure, but does
**not** make CIs honestly calibrated. This is a known limitation of the
residual bootstrap. A `--conservative-ci` flag inflates CIs ~2.4x as a
pragmatic heuristic; the correct factor is scenario-dependent (see the
generated `validation_summary.json`).

Concentration around the minimum is **not** the tested issue; the realistic
variations are non-uniform time sampling, per-point measurement error, and
missing segments.

Run the validation locally:

```bash
python tests/validation_summary.py  # generates examples/plots/validation_summary.png + .json + local validation_outliers/
```

![Validation summary](https://raw.githubusercontent.com/jochym/reflection-method/main/examples/plots/validation_summary.png)

A [scheduled workflow](.github/workflows/validation.yml) runs this benchmark
weekly and uploads the summary plot as an artifact. It does not block releases.



## Release Process

Releases are automated via GitHub Actions:

1. Tag a release: `git tag v0.2.1 && git push origin v0.2.1`
2. GitHub Actions:
   - Builds the package
   - Publishes to PyPI via [trusted publishing](https://docs.pypi.org/trusted-publishers/) (no API tokens needed)
   - Creates a GitHub Release with auto-generated changelog
3. The release appears on [PyPI](https://pypi.org/project/reflection-method/) and [GitHub Releases](https://github.com/jochym/reflection-method/releases)

The workflow uses [trusted publishing](https://docs.pypi.org/trusted-publishers/) - no API tokens needed.

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later). See [LICENSE](LICENSE).

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for API and behaviour changes in 0.2.1,
including a migration checklist for dependent projects.